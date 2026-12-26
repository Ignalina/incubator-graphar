// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Filters over the properties of vertices and edges: comparisons joined with and, or and
//! not.
//!
//! ```
//! use graphar::property;
//!
//! let filter = property("age").gt(30).and(property("name").ne("Bob"));
//! ```
//!
//! A row with no value for a compared property has no answer, as in SQL, and is not kept:
//! not by `property("age").gt(30)` and not by `!property("age").gt(30)` either. A number
//! is compared with a number of another type without rounding, and nothing but `ne` is true
//! for a NaN.

use std::{cmp::Ordering, sync::Arc};

use arrow::compute::{
    CastOptions, and_kleene, cast_with_options,
    kernels::cmp::{eq, gt, gt_eq, lt, lt_eq, neq},
    not, or_kleene, prep_null_mask_filter,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Datum, Float32Array, Float64Array, Int32Array,
    Int64Array, RecordBatch, Scalar, StringArray, TimestampMillisecondArray,
    cast::AsArray,
    types::{Float64Type, Int64Type},
};
use arrow_schema::{DataType, TimeUnit};

use crate::{
    error::{GraphArError, Result},
    writer::PropertyValue,
};

/// A filter, or a part of one: a property, a value, or what is made of them.
#[derive(Debug, Clone)]
pub enum Expr {
    Property(String),
    Value(PropertyValue),
    Compare(Box<Expr>, CompareOp, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
}

/// How [`Expr::Compare`] compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// The property `name` of each vertex or edge. An edge's ends are
/// [`SRC_INDEX_COL`](crate::SRC_INDEX_COL) and [`DST_INDEX_COL`](crate::DST_INDEX_COL).
pub fn property(name: impl Into<String>) -> Expr {
    Expr::Property(name.into())
}

/// Whether a vertex has the label `name`, for
/// [`VertexReader::vertices_where_labels`](crate::VertexReader::vertices_where_labels).
pub fn label(name: impl Into<String>) -> Expr {
    Expr::Property(name.into())
}

macro_rules! values {
    ($($from:ty => $variant:ident),*) => {$(
        impl From<$from> for PropertyValue {
            fn from(v: $from) -> Self {
                PropertyValue::$variant(v.into())
            }
        }
        impl From<$from> for Expr {
            fn from(v: $from) -> Self {
                Expr::Value(v.into())
            }
        }
    )*};
}
values!(bool => Bool, i32 => Int32, i64 => Int64, f32 => Float, f64 => Double, &str => String,
    String => String);

impl From<PropertyValue> for Expr {
    fn from(v: PropertyValue) -> Self {
        Expr::Value(v)
    }
}

impl std::ops::Not for Expr {
    type Output = Expr;
    fn not(self) -> Expr {
        Expr::Not(Box::new(self))
    }
}

impl Expr {
    fn compare(self, op: CompareOp, other: impl Into<Expr>) -> Expr {
        Expr::Compare(Box::new(self), op, Box::new(other.into()))
    }

    pub fn eq(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Eq, other)
    }

    pub fn ne(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Ne, other)
    }

    pub fn lt(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Lt, other)
    }

    pub fn le(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Le, other)
    }

    pub fn gt(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Gt, other)
    }

    pub fn ge(self, other: impl Into<Expr>) -> Expr {
        self.compare(CompareOp::Ge, other)
    }

    pub fn and(self, other: impl Into<Expr>) -> Expr {
        Expr::And(Box::new(self), Box::new(other.into()))
    }

    pub fn or(self, other: impl Into<Expr>) -> Expr {
        Expr::Or(Box::new(self), Box::new(other.into()))
    }

    /// Add the properties the filter reads to `names`, each once.
    pub(crate) fn properties<'a>(&'a self, names: &mut Vec<&'a str>) {
        match self {
            Expr::Property(name) if !names.contains(&name.as_str()) => names.push(name),
            Expr::Property(_) | Expr::Value(_) => {}
            Expr::Compare(a, _, b) | Expr::And(a, b) | Expr::Or(a, b) => {
                a.properties(names);
                b.properties(names);
            }
            Expr::Not(a) => a.properties(names),
        }
    }

    /// Which rows of `batch` the filter keeps; no nulls in it.
    pub(crate) fn mask(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        let mask = self.eval(batch)?.bools(batch.num_rows())?;
        Ok(if mask.null_count() > 0 {
            prep_null_mask_filter(&mask)
        } else {
            mask
        })
    }

    fn eval(&self, batch: &RecordBatch) -> Result<Column> {
        let rows = batch.num_rows();
        let bools = |e: &Expr| e.eval(batch)?.bools(rows);
        let array = match self {
            Expr::Property(name) => batch
                .column_by_name(name)
                .ok_or_else(|| GraphArError::PropertyNotFound(name.clone()))?
                .clone(),
            Expr::Value(value) => {
                return Ok(Column {
                    array: one_row(value)?,
                    one: true,
                });
            }
            Expr::Compare(a, op, b) => {
                Arc::new(compare(&a.eval(batch)?, *op, &b.eval(batch)?, rows)?)
            }
            Expr::And(a, b) => Arc::new(and_kleene(&bools(a)?, &bools(b)?)?),
            Expr::Or(a, b) => Arc::new(or_kleene(&bools(a)?, &bools(b)?)?),
            Expr::Not(a) => Arc::new(not(&bools(a)?)?),
        };
        Ok(Column { array, one: false })
    }

    /// Whether some row can be kept, when all that is known are the least and greatest
    /// values of properties: `range` gives them for pieces of the rows, one row per piece,
    /// and a null where a piece has none. Wrong only to the side of `true`.
    pub(crate) fn may_keep(
        &self,
        range: &impl Fn(&str) -> Result<Option<(ArrayRef, ArrayRef)>>,
    ) -> Result<bool> {
        Ok(match self {
            Expr::And(a, b) => a.may_keep(range)? && b.may_keep(range)?,
            Expr::Or(a, b) => a.may_keep(range)? || b.may_keep(range)?,
            Expr::Compare(a, op, b) => match (a.as_ref(), b.as_ref()) {
                (Expr::Property(p), Expr::Value(v)) => may_compare(range(p)?, *op, v)?,
                (Expr::Value(v), Expr::Property(p)) => may_compare(range(p)?, op.turned(), v)?,
                _ => true,
            },
            Expr::Property(_) | Expr::Value(_) | Expr::Not(_) => true,
        })
    }
}

fn may_compare(
    range: Option<(ArrayRef, ArrayRef)>,
    op: CompareOp,
    value: &PropertyValue,
) -> Result<bool> {
    let Some((min, max)) = range else {
        return Ok(true);
    };
    let pieces = min.len();
    let value = Column {
        array: one_row(value)?,
        one: true,
    };
    let test = |array: ArrayRef, op| -> Result<BooleanArray> {
        // a NaN says nothing about the other values
        let array = match array.data_type() {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                let floats = to(&array, &DataType::Float64)?;
                let floats = floats.as_primitive::<Float64Type>().iter();
                let known = floats.map(|f| f.filter(|f| !f.is_nan()));
                Arc::new(known.collect::<Float64Array>()) as ArrayRef
            }
            _ => array,
        };
        compare(&Column { array, one: false }, op, &value, pieces)
    };
    let may = match op {
        CompareOp::Lt | CompareOp::Le => test(min, op)?,
        CompareOp::Gt | CompareOp::Ge => test(max, op)?,
        CompareOp::Eq => and_kleene(&test(min, CompareOp::Le)?, &test(max, CompareOp::Ge)?)?,
        CompareOp::Ne => return Ok(true),
    };
    Ok(may.iter().any(|piece| piece != Some(false)))
}

/// The value of an expression: an array, or one row that stands for every row.
struct Column {
    array: ArrayRef,
    one: bool,
}

impl Column {
    fn bools(&self, rows: usize) -> Result<BooleanArray> {
        let Some(b) = self.array.as_boolean_opt() else {
            let what = format!("a filter needs a condition, not {}", self.array.data_type());
            return Err(GraphArError::Other(what));
        };
        Ok(if self.one {
            BooleanArray::from(vec![b.value(0); rows])
        } else {
            b.clone()
        })
    }
}

impl CompareOp {
    /// The same comparison with its sides changed.
    fn turned(self) -> Self {
        match self {
            CompareOp::Lt => CompareOp::Gt,
            CompareOp::Le => CompareOp::Ge,
            CompareOp::Gt => CompareOp::Lt,
            CompareOp::Ge => CompareOp::Le,
            same => same,
        }
    }

    /// The answer for two values in this order; `None` is a NaN on either side.
    fn holds(self, order: Option<Ordering>) -> bool {
        match self {
            CompareOp::Eq => order == Some(Ordering::Equal),
            CompareOp::Ne => order != Some(Ordering::Equal),
            CompareOp::Lt => order == Some(Ordering::Less),
            CompareOp::Le => order.is_some_and(Ordering::is_le),
            CompareOp::Gt => order == Some(Ordering::Greater),
            CompareOp::Ge => order.is_some_and(Ordering::is_ge),
        }
    }
}

fn one_row(value: &PropertyValue) -> Result<ArrayRef> {
    Ok(match value {
        PropertyValue::Bool(v) => Arc::new(BooleanArray::from(vec![*v])),
        PropertyValue::Int32(v) => Arc::new(Int32Array::from(vec![*v])),
        PropertyValue::Int64(v) => Arc::new(Int64Array::from(vec![*v])),
        PropertyValue::Float(v) => Arc::new(Float32Array::from(vec![*v])),
        PropertyValue::Double(v) => Arc::new(Float64Array::from(vec![*v])),
        PropertyValue::String(v) => Arc::new(StringArray::from(vec![v.as_str()])),
        PropertyValue::Date(v) => Arc::new(Date32Array::from(vec![*v])),
        PropertyValue::Timestamp(v) => Arc::new(TimestampMillisecondArray::from(vec![*v])),
        PropertyValue::List(_) => {
            return Err(GraphArError::Other("a filter cannot compare lists".into()));
        }
    })
}

/// `array` as `ty`, or an error when a value does not fit.
fn to(array: &ArrayRef, ty: &DataType) -> Result<ArrayRef> {
    if array.data_type() == ty {
        return Ok(array.clone());
    }
    let exact = CastOptions {
        safe: false,
        ..Default::default()
    };
    Ok(cast_with_options(array, ty, &exact)?)
}

fn compare(a: &Column, op: CompareOp, b: &Column, rows: usize) -> Result<BooleanArray> {
    use DataType::{Float64, Int64, LargeUtf8, Timestamp, Utf8, Utf8View};
    let (ta, tb) = (a.array.data_type(), b.array.data_type());
    let float = |t: &DataType| t.is_floating();
    let text = |t: &DataType| matches!(t, Utf8 | LargeUtf8 | Utf8View);
    if ta.is_integer() && float(tb) {
        let (x, y) = (to(&a.array, &Int64)?, to(&b.array, &Float64)?);
        let (x, y) = (
            x.as_primitive::<Int64Type>(),
            y.as_primitive::<Float64Type>(),
        );
        return Ok(by_row(rows, |r| {
            let (x, y) = (at(x, a.one, r)?, at(y, b.one, r)?);
            Some(op.holds(int_and_float(x, y)))
        }));
    }
    if float(ta) && tb.is_integer() {
        return compare(b, op.turned(), a, rows);
    }
    if float(ta) && float(tb) {
        // Arrow's kernels order floats totally: -0 before 0, and a NaN equal to itself
        let (x, y) = (to(&a.array, &Float64)?, to(&b.array, &Float64)?);
        let (x, y) = (
            x.as_primitive::<Float64Type>(),
            y.as_primitive::<Float64Type>(),
        );
        return Ok(by_row(rows, |r| {
            let (x, y) = (at(x, a.one, r)?, at(y, b.one, r)?);
            Some(op.holds(x.partial_cmp(&y)))
        }));
    }
    let common = match (ta, tb) {
        (a, b) if a == b && !a.is_nested() => a.clone(),
        (a, b) if a.is_integer() && b.is_integer() => Int64,
        (a, b) if text(a) && text(b) => LargeUtf8,
        // the finer unit holds both
        (Timestamp(a, None), Timestamp(b, None)) => Timestamp(finer(*a, *b), None),
        (a, b) => {
            let what = format!("a filter cannot compare {a} with {b}");
            return Err(GraphArError::Other(what));
        }
    };
    let side = |c: &Column| -> Result<Box<dyn Datum>> {
        let array = to(&c.array, &common)?;
        Ok(if c.one {
            Box::new(Scalar::new(array))
        } else {
            Box::new(array)
        })
    };
    let (x, y) = (side(a)?, side(b)?);
    let (x, y) = (x.as_ref(), y.as_ref());
    let out = match op {
        CompareOp::Eq => eq(x, y),
        CompareOp::Ne => neq(x, y),
        CompareOp::Lt => lt(x, y),
        CompareOp::Le => lt_eq(x, y),
        CompareOp::Gt => gt(x, y),
        CompareOp::Ge => gt_eq(x, y),
    }?;
    Ok(if a.one && b.one {
        by_row(rows, |_| at_bool(&out))
    } else {
        out
    })
}

fn finer(a: TimeUnit, b: TimeUnit) -> TimeUnit {
    let units = [
        TimeUnit::Nanosecond,
        TimeUnit::Microsecond,
        TimeUnit::Millisecond,
    ];
    let finest = units.into_iter().find(|u| *u == a || *u == b);
    finest.unwrap_or(TimeUnit::Second)
}

fn by_row(rows: usize, f: impl Fn(usize) -> Option<bool>) -> BooleanArray {
    (0..rows).map(f).collect()
}

fn at_bool(one: &BooleanArray) -> Option<bool> {
    one.is_valid(0).then(|| one.value(0))
}

fn at<T: arrow_array::ArrowPrimitiveType>(
    array: &arrow_array::PrimitiveArray<T>,
    one: bool,
    row: usize,
) -> Option<T::Native> {
    let row = if one { 0 } else { row };
    array.is_valid(row).then(|| array.value(row))
}

/// An integer against a double, with no rounding: an int64 past 2^53 may have no double.
fn int_and_float(i: i64, f: f64) -> Option<Ordering> {
    const TWO_63: f64 = 9223372036854775808.0;
    if f.is_nan() {
        None
    } else if f >= TWO_63 {
        Some(Ordering::Less)
    } else if f < -TWO_63 {
        Some(Ordering::Greater)
    } else {
        // the whole part fits in an int64; what is left decides when it is equal
        let order = i.cmp(&(f.trunc() as i64));
        Some(order.then(0.0.partial_cmp(&f.fract())?))
    }
}
