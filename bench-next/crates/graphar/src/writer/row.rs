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

//! Rows of named values, and the columns they become.

use std::{borrow::Cow, collections::HashSet, sync::Arc};

use arrow::compute::{CastOptions, cast, cast_with_options};
use arrow_array::{
    Array, ArrayRef, RecordBatch,
    builder::{
        BooleanBuilder, Date32Builder, Float32Builder, Float64Builder, Int32Builder, Int64Builder,
        ListBuilder, StringBuilder, TimestampMillisecondBuilder,
    },
    cast::AsArray,
};
use arrow_schema::{DataType as ArrowDataType, Schema};

use crate::{
    error::{GraphArError, Result},
    metadata::{Property, PropertyGroup},
    types::{Cardinality, DataType},
    writer::options::ValidateLevel,
};

/// Dynamically typed property value.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyValue {
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float(f32),
    Double(f64),
    String(String),
    /// Days since the UNIX epoch, for a `date` property.
    Date(i32),
    /// Milliseconds since the UNIX epoch, for a `timestamp` property.
    Timestamp(i64),
    /// The items of a `list<T>` property. An empty `Vec` is an empty (non-null)
    /// list, a missing property a null list, and an item of another type than
    /// `T` a null item.
    List(Vec<PropertyValue>),
}

impl PropertyValue {
    /// The name of its type; a list is named by its first item.
    fn type_name(&self) -> Cow<'static, str> {
        match self {
            PropertyValue::Bool(_) => "bool".into(),
            PropertyValue::Int32(_) => "int32".into(),
            PropertyValue::Int64(_) => "int64".into(),
            PropertyValue::Float(_) => "float".into(),
            PropertyValue::Double(_) => "double".into(),
            PropertyValue::String(_) => "string".into(),
            PropertyValue::Date(_) => "date".into(),
            PropertyValue::Timestamp(_) => "timestamp".into(),
            PropertyValue::List(items) => match items.first() {
                Some(item) => format!("list<{}>", item.type_name()).into(),
                None => "list".into(),
            },
        }
    }

    /// Whether a property of type `ty` can hold it. A single value is a list of one.
    fn fits(&self, ty: &DataType) -> bool {
        match (self, ty) {
            (PropertyValue::List(items), DataType::List(item)) => {
                items.iter().all(|v| v.fits(item))
            }
            (PropertyValue::List(_), _) => false,
            (one, DataType::List(item)) => one.fits(item),
            (PropertyValue::Bool(_), DataType::Bool)
            | (PropertyValue::Int32(_), DataType::Int32)
            | (PropertyValue::Int64(_), DataType::Int64)
            | (PropertyValue::Float(_), DataType::Float)
            | (PropertyValue::Double(_), DataType::Double)
            | (PropertyValue::String(_), DataType::String)
            | (PropertyValue::Date(_), DataType::Date)
            | (PropertyValue::Timestamp(_), DataType::Timestamp) => true,
            (one, DataType::UserDefined(ty)) => one.type_name() == ty.as_str(),
            _ => false,
        }
    }
}

/// The named values of a row, each name once.
pub(crate) type Properties = Vec<(String, PropertyValue)>;

pub(crate) fn set(row: &mut Properties, name: String, value: PropertyValue) {
    match row.iter_mut().find(|(n, _)| *n == name) {
        Some(slot) => slot.1 = value,
        None => push(row, name, value),
    }
}

/// Add a name the row does not have. Most rows have one property, and a `Vec` makes room for
/// four at its first.
fn push(row: &mut Properties, name: String, value: PropertyValue) {
    if row.is_empty() {
        row.reserve_exact(1);
    }
    row.push((name, value));
}

/// Add `value` to the list under `name`, which is made when it is not there.
pub(crate) fn append(row: &mut Properties, name: String, value: PropertyValue) {
    match row.iter_mut().find(|(n, _)| *n == name) {
        Some((_, PropertyValue::List(items))) => items.push(value),
        Some((_, one)) => {
            let first = std::mem::replace(one, PropertyValue::List(Vec::new()));
            *one = PropertyValue::List(vec![first, value]);
        }
        None => push(row, name, PropertyValue::List(vec![value])),
    }
}

/// Anything that exposes named [`PropertyValue`]s — the row type the column
/// builders read from. Implemented for [`Vertex`](crate::Vertex) and
/// [`Edge`](crate::Edge), so the edge writer builds property chunks straight
/// from its edges instead of cloning each one into a pseudo-vertex first.
pub trait HasProperties {
    /// Every value of the row with its name.
    fn property_list(&self) -> &[(String, PropertyValue)];

    #[inline]
    fn get_property(&self, name: &str) -> Option<&PropertyValue> {
        let found = self.property_list().iter().find(|(n, _)| n == name);
        found.map(|(_, v)| v)
    }
}

impl<T: HasProperties> HasProperties for &T {
    #[inline]
    fn property_list(&self) -> &[(String, PropertyValue)] {
        (**self).property_list()
    }
}

/// An error when a row holds a value under a name that is none of the properties of
/// `groups`, or one its property cannot hold. `first` is the number of the first row.
pub(crate) fn check_rows<T: HasProperties>(
    rows: &[T],
    first: u64,
    groups: &[PropertyGroup],
    level: ValidateLevel,
) -> Result<()> {
    if level == ValidateLevel::None {
        return Ok(());
    }
    let declared: Vec<(&Property, DataType)> = groups
        .iter()
        .flat_map(|g| &g.properties)
        .map(|p| (p, p.value_type()))
        .collect();
    for (row, values) in rows.iter().enumerate() {
        for (name, value) in values.property_list() {
            let row = first + row as u64;
            let Some((_, ty)) = declared.iter().find(|(p, _)| p.name == *name) else {
                let what = format!("row {row}: there is no property `{name}`");
                return Err(GraphArError::Other(what));
            };
            if !value.fits(ty) {
                return Err(GraphArError::Other(format!(
                    "row {row}: `{name}` is declared {}, the value is {}",
                    ty.name(),
                    value.type_name()
                )));
            }
        }
    }
    Ok(())
}

/// The columns of `group` from `table`, by name and in any order, with the declared types. A
/// column of another type is cast; `level` says what happens to a value that does not
/// survive it.
pub(crate) fn group_columns(
    table: &RecordBatch,
    group: &PropertyGroup,
    level: ValidateLevel,
) -> Result<RecordBatch> {
    let mut fields = Vec::with_capacity(group.properties.len());
    let mut columns = Vec::with_capacity(group.properties.len());
    for (property, field) in group.properties.iter().zip(group.arrow_schema().fields()) {
        let name = &property.name;
        let column = table
            .column_by_name(name)
            .ok_or_else(|| GraphArError::PropertyNotFound(name.clone()))?;
        if let DataType::UserDefined(_) = property.data_type {
            let ty = column.data_type().clone();
            fields.push(Arc::new(field.as_ref().clone().with_data_type(ty)));
            columns.push(column.clone());
            continue;
        }
        fields.push(field.clone());
        let (from, to) = (column.data_type(), field.data_type());
        if level == ValidateLevel::Strong && DataType::from_arrow(from) != DataType::from_arrow(to)
        {
            let from = DataType::from_arrow(from).map_or(format!("{from}"), |t| t.name());
            let to = property.value_type().name();
            let what = format!("the column `{name}` is {from}, the property is {to}");
            return Err(GraphArError::Other(what));
        }
        let column = if from == to {
            column.clone()
        } else {
            let options = CastOptions {
                safe: level == ValidateLevel::None,
                ..Default::default()
            };
            let as_declared = cast_with_options(column, to, &options)
                .map_err(|e| GraphArError::Other(format!("the column `{name}`: {e}")))?;
            // the cast of a float to an integer drops the fraction
            if level != ValidateLevel::None
                && from.is_floating()
                && to.is_integer()
                && cast(&as_declared, from)?.as_ref() != column.as_ref()
            {
                let what = format!("the column `{name}` holds numbers that are not {to}");
                return Err(GraphArError::Other(what));
            }
            as_declared
        };
        if level == ValidateLevel::Strong && property.cardinality == Cardinality::Set {
            check_set(name, &column)?;
        }
        columns.push(column);
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// An error when a list of the column holds a value twice.
fn check_set(name: &str, column: &ArrayRef) -> Result<()> {
    let ArrowDataType::List(item) = column.data_type() else {
        return Ok(());
    };
    let lists = column.as_list::<i32>();
    let sort = arrow::row::SortField::new(item.data_type().clone());
    let rows = arrow::row::RowConverter::new(vec![sort])?;
    let rows = { rows }.convert_columns(&[lists.values().clone()])?;
    for row in (0..lists.len()).filter(|r| lists.is_valid(*r)) {
        let (from, to) = (lists.value_offsets()[row], lists.value_offsets()[row + 1]);
        let mut seen = HashSet::new();
        if !(from..to).all(|i| seen.insert(rows.row(i as usize))) {
            let what = format!("row {row}: the set `{name}` holds a value twice");
            return Err(GraphArError::Other(what));
        }
    }
    Ok(())
}

/// The columns of every group of `groups`, from rows.
pub(crate) fn table_of<T: HasProperties>(
    rows: &[T],
    groups: &[PropertyGroup],
) -> Result<(Vec<arrow_schema::FieldRef>, Vec<ArrayRef>)> {
    let (mut fields, mut columns) = (Vec::new(), Vec::new());
    for group in groups {
        fields.extend(group.arrow_schema().fields().iter().cloned());
        for property in &group.properties {
            columns.push(build_column(rows, &property.name, &property.value_type())?);
        }
    }
    Ok((fields, columns))
}

/// The rows as one table with a column per property of `group`.
pub fn build_record_batch_for_edges<T: HasProperties>(
    rows: &[T],
    group: &PropertyGroup,
) -> Result<RecordBatch> {
    let (fields, columns) = table_of(rows, std::slice::from_ref(group))?;
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// One column from the rows. The property key is resolved once per column;
/// each row only does the name lookup and appends straight into the typed
/// builder. A value of another type or a missing key appends a null.
fn build_column<T: HasProperties>(items: &[T], name: &str, ty: &DataType) -> Result<ArrayRef> {
    let rows = items.len();
    macro_rules! scalar {
        ($builder:expr, $variant:ident, $value:expr) => {{
            let mut b = $builder;
            for v in items {
                match v.get_property(name) {
                    Some(PropertyValue::$variant(x)) => b.append_value($value(x)),
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish()) as ArrayRef
        }};
    }
    macro_rules! list {
        ($builder:expr, $variant:ident, $value:expr) => {{
            let mut b = ListBuilder::new($builder);
            for v in items {
                match v.get_property(name) {
                    Some(PropertyValue::List(list)) => {
                        for item in list {
                            match item {
                                PropertyValue::$variant(x) => b.values().append_value($value(x)),
                                _ => b.values().append_null(),
                            }
                        }
                        b.append(true);
                    }
                    Some(PropertyValue::$variant(x)) => {
                        b.values().append_value($value(x));
                        b.append(true);
                    }
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish()) as ArrayRef
        }};
    }
    let copy_bool = |x: &bool| *x;
    let copy_i32 = |x: &i32| *x;
    let copy_i64 = |x: &i64| *x;
    let copy_f32 = |x: &f32| *x;
    let copy_f64 = |x: &f64| *x;
    fn text(x: &String) -> &str {
        x
    }
    Ok(match ty {
        DataType::Bool => scalar!(BooleanBuilder::with_capacity(rows), Bool, copy_bool),
        DataType::Int32 => scalar!(Int32Builder::with_capacity(rows), Int32, copy_i32),
        DataType::Int64 => scalar!(Int64Builder::with_capacity(rows), Int64, copy_i64),
        DataType::Float => scalar!(Float32Builder::with_capacity(rows), Float, copy_f32),
        DataType::Double => scalar!(Float64Builder::with_capacity(rows), Double, copy_f64),
        DataType::String => scalar!(StringBuilder::with_capacity(rows, 0), String, text),
        DataType::Date => scalar!(Date32Builder::with_capacity(rows), Date, copy_i32),
        DataType::Timestamp => {
            scalar!(
                TimestampMillisecondBuilder::with_capacity(rows),
                Timestamp,
                copy_i64
            )
        }
        DataType::Time => {
            return Err(GraphArError::Other(format!(
                "property `{name}`: the row builders do not take `time` values"
            )));
        }
        DataType::UserDefined(ty) => {
            return Err(GraphArError::Other(format!(
                "property `{name}`: the row builders do not take values of the type `{ty}`"
            )));
        }
        DataType::List(item) => match item.as_ref() {
            DataType::Bool => list!(BooleanBuilder::new(), Bool, copy_bool),
            DataType::Int32 => list!(Int32Builder::new(), Int32, copy_i32),
            DataType::Int64 => list!(Int64Builder::new(), Int64, copy_i64),
            DataType::Float => list!(Float32Builder::new(), Float, copy_f32),
            DataType::Double => list!(Float64Builder::new(), Double, copy_f64),
            DataType::String => list!(StringBuilder::new(), String, text),
            DataType::Date => list!(Date32Builder::new(), Date, copy_i32),
            DataType::Timestamp => list!(TimestampMillisecondBuilder::new(), Timestamp, copy_i64),
            other => {
                return Err(GraphArError::Other(format!(
                    "property `{name}`: the row builders do not take list<{}> values",
                    other.name()
                )));
            }
        },
    })
}
