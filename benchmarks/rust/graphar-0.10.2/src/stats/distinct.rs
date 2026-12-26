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

//! How many different values a column has, as HyperLogLog (Flajolet et al. 2007) estimates
//! it, with the estimator of Ertl (2017), which needs no tables and no correction by size.

use arrow_array::{
    Array, GenericListArray, OffsetSizeTrait,
    cast::AsArray,
    downcast_primitive_array,
    types::{Float32Type, Float64Type},
};
use arrow_schema::DataType;

use arrow::datatypes::ToByteSlice;

use crate::error::{GraphArError, Result};

/// So many bits of a hash choose a register: 16 KiB for a column, a standard error of
/// 1.04 / sqrt(2^14) = 0.8 %.
const BITS: u32 = 14;
const REGISTERS: usize = 1 << BITS;

/// The values of a column, in a fixed room. Two of them give the sketch of all their values.
pub(crate) struct Sketch {
    /// The longest run of zeros, and one, among the hashes of each register.
    registers: Vec<u8>,
    rows: u64,
    nulls: u64,
}

impl Default for Sketch {
    fn default() -> Self {
        Self {
            registers: vec![0; REGISTERS],
            rows: 0,
            nulls: 0,
        }
    }
}

impl Sketch {
    /// Add every row of `column`.
    pub fn add(&mut self, column: &dyn Array) -> Result<()> {
        self.rows += column.len() as u64;
        let (registers, nulls) = (&mut self.registers, &mut self.nulls);
        hashes(column, &mut |hash| match hash {
            Some(hash) => {
                let register = &mut registers[(hash >> (64 - BITS)) as usize];
                // the set bit ends the run when the other bits are all 0
                let run = (hash << BITS | 1 << (BITS - 1)).leading_zeros() as u8 + 1;
                *register = run.max(*register);
            }
            None => *nulls += 1,
        })
    }

    pub fn merge(&mut self, other: &Self) {
        for (own, other) in self.registers.iter_mut().zip(&other.registers) {
            *own = (*own).max(*other);
        }
        self.rows += other.rows;
        self.nulls += other.nulls;
    }

    pub fn nulls(&self) -> u64 {
        self.nulls
    }

    /// The estimate, never more than there are values.
    pub fn distinct(&self) -> u64 {
        const LONGEST: usize = (64 - BITS) as usize + 1;
        let m = REGISTERS as f64;
        let mut count = [0u32; LONGEST + 1];
        for register in &self.registers {
            count[*register as usize] += 1;
        }
        let mut z = m * tau(1.0 - f64::from(count[LONGEST]) / m);
        for n in count[1..LONGEST].iter().rev() {
            z = 0.5 * (z + f64::from(*n));
        }
        z += m * sigma(f64::from(count[0]) / m);
        let estimate = m * m / (2.0 * std::f64::consts::LN_2 * z);
        (estimate.round() as u64).min(self.rows - self.nulls)
    }
}

/// x + sum of x^(2^k) 2^(k-1), for the registers no value came to.
fn sigma(mut x: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    let (mut y, mut z) = (1.0, x);
    loop {
        x *= x;
        let before = z;
        z += x * y;
        y += y;
        if z == before {
            return z;
        }
    }
}

/// The same for the registers that are full.
fn tau(mut x: f64) -> f64 {
    if x == 0.0 || x == 1.0 {
        return 0.0;
    }
    let (mut y, mut z) = (1.0, 1.0 - x);
    loop {
        x = x.sqrt();
        let before = z;
        y *= 0.5;
        z -= (1.0 - x).powi(2) * y;
        if z == before {
            return z / 3.0;
        }
    }
}

/// The last step of SplitMix64: every bit of `x` changes about half of the bits. It is fixed
/// here, so a number that was saved is found again by another version.
fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ x >> 31
}

/// The hash of `bytes`, eight at a time in the way of MurmurHash3.
fn hash(bytes: &[u8]) -> u64 {
    let step = |h: u64, word: u64| {
        let word = word.wrapping_mul(0x87C3_7B91_1142_53D5).rotate_left(31);
        (h ^ word.wrapping_mul(0x4CF5_AD43_2745_937F))
            .rotate_left(27)
            .wrapping_mul(5)
            .wrapping_add(0x52DC_E729)
    };
    let (words, rest) = bytes.as_chunks::<8>();
    let mut h = words
        .iter()
        .fold(bytes.len() as u64, |h, w| step(h, u64::from_le_bytes(*w)));
    if !rest.is_empty() {
        let mut word = [0; 8];
        word[..rest.len()].copy_from_slice(rest);
        h = step(h, u64::from_le_bytes(word));
    }
    mix(h)
}

/// Equal numbers have one hash: 0.0 and -0.0, and every NaN.
fn real(x: f64) -> u64 {
    mix(match x {
        x if x.is_nan() => f64::NAN.to_bits(),
        x => (x + 0.0).to_bits(),
    })
}

/// Give the hash of every row, `None` where there is no value.
fn hashes(column: &dyn Array, give: &mut dyn FnMut(Option<u64>)) -> Result<()> {
    macro_rules! each {
        ($values:expr, $hash:expr) => {
            $values.iter().for_each(|v| give(v.map($hash)))
        };
    }
    match column.data_type() {
        DataType::Null => (0..column.len()).for_each(|_| give(None)),
        DataType::Boolean => each!(column.as_boolean(), |v| mix(u64::from(v))),
        DataType::Float32 => {
            each!(column.as_primitive::<Float32Type>(), |v| real(f64::from(v)))
        }
        DataType::Float64 => each!(column.as_primitive::<Float64Type>(), real),
        DataType::Utf8 => each!(column.as_string::<i32>(), |v| hash(v.as_bytes())),
        DataType::LargeUtf8 => each!(column.as_string::<i64>(), |v| hash(v.as_bytes())),
        DataType::Utf8View => each!(column.as_string_view(), |v| hash(v.as_bytes())),
        DataType::Binary => each!(column.as_binary::<i32>(), hash),
        DataType::LargeBinary => each!(column.as_binary::<i64>(), hash),
        DataType::BinaryView => each!(column.as_binary_view(), hash),
        DataType::List(_) => lists(column.as_list::<i32>(), give)?,
        DataType::LargeList(_) => lists(column.as_list::<i64>(), give)?,
        _ => downcast_primitive_array!(
            column => each!(column, |v| hash(v.to_byte_slice())),
            other => {
                let what = format!("values of type {other} are not counted");
                return Err(GraphArError::Other(what));
            }
        ),
    }
    Ok(())
}

fn lists<O: OffsetSizeTrait>(
    lists: &GenericListArray<O>,
    give: &mut dyn FnMut(Option<u64>),
) -> Result<()> {
    for list in lists.iter() {
        let Some(items) = list else {
            give(None);
            continue;
        };
        let mut all = items.len() as u64;
        // an item that is not there is one of its own
        hashes(&items, &mut |item| {
            all = mix(all ^ item.unwrap_or(1)).rotate_left(7)
        })?;
        give(Some(mix(all)));
    }
    Ok(())
}
