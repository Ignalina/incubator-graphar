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

//! What a cast of a table's column to its declared type loses.

use arrow::{
    buffer::BooleanBuffer,
    compute::{can_cast_types, cast},
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, ListArray, PrimitiveArray, cast::AsArray,
    downcast_primitive_array,
};
use arrow_schema::{
    DataType::{self, *},
    TimeUnit::{Microsecond, Millisecond, Nanosecond, Second},
};

use crate::error::Result;

/// The first row of `column` with a value that is another one in `declared`, which is `column` cast
/// to the declared type, or that is gone there.
pub(super) fn first_lost(column: &ArrayRef, declared: &ArrayRef) -> Result<Option<usize>> {
    Ok(lost(column, declared)?.set_indices().next())
}

/// Which rows of `column` have a value that is another one in `declared`, or is gone there.
fn lost(column: &ArrayRef, declared: &ArrayRef) -> Result<BooleanBuffer> {
    let (from, to) = (column.data_type(), declared.data_type());
    match (from, to) {
        (Dictionary(_, values), _) => return lost(&cast(column, values)?, declared),
        (RunEndEncoded(_, values), _) => {
            return lost(&cast(column, values.data_type())?, declared);
        }
        (
            List(item)
            | LargeList(item)
            | FixedSizeList(item, _)
            | ListView(item)
            | LargeListView(item),
            List(_),
        ) => {
            // the same lists with the items of the column
            let lists = cast(column, &List(item.clone()))?;
            let lists = lists.as_list::<i32>();
            let (was, mut is) = (items_of(lists), items_of(declared.as_list::<i32>()));
            if is.len() != was.len() {
                // one of them has items in the place of a list that is missing
                is = cast(&was, is.data_type())?;
            }
            let items = lost(&was, &is)?;
            let ends = lists.value_offsets();
            let end = |row: usize| (ends[row] - ends[0]) as usize;
            let any = |row| (end(row)..end(row + 1)).any(|item| items.value(item));
            let rows = 0..lists.len();
            return Ok(rows.map(|row| lists.is_valid(row) && any(row)).collect());
        }
        // each value is a list of one
        (_, List(_)) => return lost(column, declared.as_list::<i32>().values()),
        _ => {}
    }
    let there = column.logical_nulls();
    let there = |row| there.as_ref().is_none_or(|there| there.is_valid(row));
    let rows = 0..column.len();
    let gone = declared.logical_null_count() > column.logical_null_count();
    let gone = |row| gone && there(row) && declared.is_null(row);
    let mut lost: BooleanBuffer = rows.clone().map(gone).collect();
    if holds(from, to) {
        return Ok(lost);
    }
    // a value is looked at in its own type, to which what became of it is cast back
    let seen_as = match (from, to) {
        // the instant stays, the zone does not
        (Timestamp(unit, _), Timestamp(..)) => vec![Timestamp(*unit, None)],
        // a text can have more digits, or a time after its date. There are nanoseconds for the
        // years 1677 to 2262 only: a text without a value in a type is null there
        (_, Date32 | Timestamp(..)) if from.is_string() => {
            vec![Timestamp(Nanosecond, None), Timestamp(Microsecond, None)]
        }
        (_, Time32(_)) if from.is_string() => vec![Time64(Nanosecond)],
        _ => vec![from.clone()],
    };
    for ty in &seen_as {
        // a timestamp cannot be made of the time of its day
        if !can_cast_types(to, ty) {
            return Ok(rows.map(there).collect());
        }
        let (was, is) = (cast(column, ty)?, cast(declared, ty)?);
        let (was, is) = (was.as_ref(), is.as_ref());
        let others = downcast_primitive_array! {
            (was, is) => { others(was, is) }
            _ => rows.clone().map(there).collect(),
        };
        lost = &lost | &others;
    }
    Ok(lost)
}

/// The items from the first of `lists` to the last: a part of a column has the items of all of it.
fn items_of(lists: &ListArray) -> ArrayRef {
    let ends = lists.value_offsets();
    let (first, last) = (ends[0] as usize, ends[lists.len()] as usize);
    lists.values().slice(first, last - first)
}

/// Whether `to` has every value of `from`, but for those that the cast to it makes null.
fn holds(from: &DataType, to: &DataType) -> bool {
    match (from, to) {
        (Null | Boolean, _) | (_, Utf8) => true,
        (_, Boolean | Int32 | Int64 | Float32 | Float64) if from.is_string() => true,
        (_, Int32 | Int64) => from.is_integer(),
        (Int8 | Int16 | UInt8 | UInt16 | Float16, Float32 | Float64) => true,
        (Int32 | UInt32 | Float32, Float64) => true,
        (Date32 | Date64 | Timestamp(Second | Millisecond, _), Timestamp(Millisecond, _)) => true,
        (Time32(_), Time32(Millisecond)) => true,
        _ => false,
    }
}

/// Which values of `was` are other ones in `is`, or are gone there. A NaN is the same as any other.
fn others<T: ArrowPrimitiveType>(was: &PrimitiveArray<T>, is: &PrimitiveArray<T>) -> BooleanBuffer {
    let is_nan = |value: T::Native| value.partial_cmp(&value).is_none();
    let other = |(was, is)| match (was, is) {
        (Some(was), Some(is)) => was != is && !(is_nan(was) && is_nan(is)),
        (Some(_), None) => true,
        (None, _) => false,
    };
    was.iter().zip(is).map(other).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        Date64Array, Decimal128Array, FixedSizeListArray, Float64Array, Int64Array, StringArray,
        TimestampSecondArray,
        types::{Float32Type, Float64Type},
    };
    use arrow_schema::Field;

    use super::*;

    fn first(column: &ArrayRef, to: &DataType) -> Option<usize> {
        let declared = cast(column, to).unwrap();
        first_lost(column, &declared).unwrap()
    }

    fn double(values: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(Float64Array::from(values))
    }

    #[test]
    fn a_number_that_is_rounded_or_gone() {
        let int = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let price =
            Decimal128Array::from(vec![Some(1234), None, Some(123_456_789_012_345_678_901)]);
        let price = price.with_precision_and_scale(38, 2).unwrap();
        let price: ArrayRef = Arc::new(price);
        // the missing value of R is a NaN with a number in it
        let missing = f64::from_bits(0x7FF0_0000_0000_07A2);
        let text: ArrayRef = Arc::new(StringArray::from(vec!["0.1", "1e3", "x"]));
        for (column, to, row) in [
            (int(vec![1, 0, 2]), Boolean, Some(2)),
            (int(vec![1, i64::MAX]), Float64, Some(1)),
            (int(vec![1, 1 << 40]), Int32, Some(1)),
            (int(vec![1, i64::MIN]), Utf8, None),
            (price.clone(), Float64, Some(2)),
            (price, Int64, Some(0)),
            (double(vec![None, Some(missing), Some(-0.0)]), Float32, None),
            (double(vec![Some(0.0), Some(f64::NAN)]), Int32, Some(1)),
            (text.clone(), Float64, Some(2)),
            (text, Int32, Some(0)),
        ] {
            assert_eq!(first(&column, &to), row, "{column:?} as {to}");
        }
    }

    #[test]
    fn a_time_that_is_cut() {
        let text = |values: Vec<&str>| Arc::new(StringArray::from(values)) as ArrayRef;
        let day: ArrayRef = Arc::new(Date64Array::from(vec![86_400_000, 86_400_001]));
        // the first second of 2020 in Stockholm
        let start = |zone| {
            let start = TimestampSecondArray::from(vec![1_577_833_200]);
            Arc::new(start.with_timezone(zone)) as ArrayRef
        };
        let instant = Timestamp(Millisecond, None);
        for (column, to, row) in [
            (day, Date32, Some(1)),
            (start("+01:00"), Date32, None),
            (start("+02:00"), Date32, Some(0)),
            (start("+02:00"), instant.clone(), None),
            // the date is lost
            (start("+01:00"), Time32(Millisecond), Some(0)),
            (
                text(vec!["2020-01-01T10:00:00.123", "2020-01-01T10:00:00.1234"]),
                instant.clone(),
                Some(1),
            ),
            (text(vec!["9999-12-31T23:59:59.999999"]), instant, Some(0)),
            (
                text(vec![
                    "2020-01-01",
                    "20200101",
                    "2020-01-01T00:00:00",
                    "2020-01-01T10:00:00",
                ]),
                Date32,
                Some(3),
            ),
            (
                text(vec!["10:00:00.123", "10:00:00.1234"]),
                Time32(Millisecond),
                Some(1),
            ),
        ] {
            assert_eq!(first(&column, &to), row, "{column:?} as {to}");
        }
    }

    /// The row of a list is told, not the place of its item, for every kind of list.
    #[test]
    fn a_list_with_an_item_that_is_lost() {
        let (half, tenth) = (Some(0.5), Some(0.1));
        let lists = vec![
            Some(vec![tenth, tenth]),
            None,
            Some(vec![None, half]),
            Some(vec![half, tenth]),
        ];
        let some: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(
            lists.clone(),
        ));
        let two = FixedSizeListArray::from_iter_primitive::<Float64Type, _, _>(lists, 2);
        let item = Arc::new(Field::new("item", Float64, true));
        let to = List(Arc::new(Field::new("item", Float32, true)));
        for column in [
            cast(&some, &LargeList(item.clone())).unwrap(),
            cast(&some, &ListView(item.clone())).unwrap(),
            Arc::new(two),
            some,
        ] {
            assert_eq!(first(&column, &to), Some(0), "{}", column.data_type());
            assert_eq!(
                first(&column.slice(1, 3), &to),
                Some(2),
                "{}",
                column.data_type()
            );
            assert_eq!(
                first(&column.slice(1, 2), &to),
                None,
                "{}",
                column.data_type()
            );
        }
        // each value as a list of one
        assert_eq!(first(&double(vec![half, None, tenth]), &to), Some(2));
    }

    /// A missing list can have items in one of the two columns only.
    #[test]
    fn a_list_after_a_missing_one() {
        for (value, row) in [(0.1, Some(1)), (0.25, None)] {
            let was = vec![None, Some(vec![Some(0.5), Some(value)])];
            let was = FixedSizeListArray::from_iter_primitive::<Float64Type, _, _>(was, 2);
            let is = vec![None, Some(vec![Some(0.5), Some(value as f32)])];
            let is = ListArray::from_iter_primitive::<Float32Type, _, _>(is);
            assert_eq!((was.values().len(), is.values().len()), (4, 2));
            let (was, is): (ArrayRef, ArrayRef) = (Arc::new(was), Arc::new(is));
            assert_eq!(first_lost(&was, &is).unwrap(), row);
        }
    }

    #[test]
    fn a_column_of_a_dictionary_or_of_runs() {
        let column = double(vec![Some(0.5), None, Some(0.5), Some(0.1), Some(0.1)]);
        let ends = Arc::new(Field::new("run_ends", Int32, false));
        for layout in [
            Dictionary(Box::new(Int8), Box::new(Float64)),
            RunEndEncoded(ends, Arc::new(Field::new("values", Float64, true))),
        ] {
            let column = cast(&column, &layout).unwrap();
            assert_eq!(first(&column, &Float32), Some(3), "{layout}");
            assert_eq!(first(&column, &Utf8), None, "{layout}");
        }
    }
}
