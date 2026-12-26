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

//! A list in its order, and the files that are pieces of it.

use std::{ops::Range, sync::Arc};

use arrow::compute::{concat, take};
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, UInt64Array};
use arrow_schema::ArrowError;

use crate::cores::Cores;

/// The edges of a list in its order.
#[derive(Debug)]
pub(crate) struct Order {
    /// Where the edges of each vertex start, and the end of the last.
    starts: Vec<usize>,
    /// The number of the first vertex.
    vertex: i64,
    /// The edges, in parts that follow each other, with the place of the first edge of each. There
    /// is none when they stand in the table in this order.
    parts: Vec<(usize, Part)>,
}

/// Edges that follow each other in a list.
#[derive(Debug)]
pub(crate) struct Part {
    /// The ends that are not aligned, when they were moved to this order.
    pub others: Option<Int64Array>,
    pub rest: Rest,
}

/// The rest of the edges of a part.
#[derive(Debug)]
pub(crate) enum Rest {
    /// Their rows in the table.
    Rows(UInt64Array),
    /// Their only property, moved to this order.
    Property(ArrayRef),
    /// They have no property.
    Nothing,
}

/// So many bytes or more are given back beside other work.
const ASIDE: usize = 16 << 20;

impl Part {
    fn len(&self) -> usize {
        let rest = match &self.rest {
            Rest::Rows(rows) => rows.len(),
            Rest::Property(values) => values.len(),
            Rest::Nothing => 0,
        };
        self.others.as_ref().map_or(rest, Int64Array::len)
    }
}

impl Order {
    pub fn new(starts: Vec<usize>, vertex: i64, parts: impl IntoIterator<Item = Part>) -> Self {
        let mut first = 0;
        let parts = parts.into_iter().map(|part| {
            let at = first;
            first += part.len();
            (at, part)
        });
        Self {
            parts: parts.collect(),
            starts,
            vertex,
        }
    }

    /// Where the edges of each vertex start, and the end of the last: the number of edges.
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// Whether the edges are in another order than in the table.
    pub fn is_moved(&self) -> bool {
        !self.parts.is_empty()
    }

    /// The aligned ends of these edges. They are the numbers of the vertices, each as often as it
    /// has edges: so they are made from where these start.
    fn aligned(&self, edges: Range<usize>) -> Int64Array {
        let mut ends = Vec::with_capacity(edges.len());
        // the last vertex that starts at the first edge or before it has this edge
        let mut vertex = self.starts.partition_point(|s| *s <= edges.start);
        while let Some(end) = self.starts.get(vertex).filter(|_| ends.len() < edges.len()) {
            let end = (*end).min(edges.end) - edges.start;
            ends.resize(end, self.vertex + vertex as i64 - 1);
            vertex += 1;
        }
        ends.into()
    }

    /// The parts that have these edges, and which of theirs these are.
    fn parts(&self, edges: Range<usize>) -> impl Iterator<Item = (&Part, Range<usize>)> {
        let after = self.parts.partition_point(|(at, _)| *at <= edges.start);
        let parts = self.parts[after.saturating_sub(1)..].iter();
        let parts = parts.take_while(move |(at, _)| *at < edges.end);
        let here = move |(at, part): &'_ (usize, Part)| {
            edges.start.saturating_sub(*at)..(edges.end - at).min(part.len())
        };
        parts.map(move |part| (&part.1, here(part)))
    }

    /// Give the memory back: when it is much beside the work that comes next.
    pub fn free(self, cores: &Cores, threads: Option<usize>) {
        // about 16 bytes for an edge that was moved and 8 for a vertex
        let edges: usize = self.parts.iter().map(|(_, part)| part.len()).sum();
        if 16 * edges + 8 * self.starts.len() >= ASIDE && threads != Some(1) {
            cores.drop_aside(self);
        }
    }
}

/// A file of a list whose table is in another order.
pub(crate) struct Listed {
    order: Arc<Order>,
    /// Its edges, which follow each other in the list.
    edges: Range<usize>,
    /// The table of the ends, or of a property group.
    table: RecordBatch,
    /// In the table of the ends the column of the aligned ones.
    aligned: Option<usize>,
}

impl Listed {
    pub fn new(
        order: Arc<Order>,
        edges: Range<usize>,
        table: RecordBatch,
        aligned: Option<usize>,
    ) -> Self {
        Self {
            order,
            edges,
            table,
            aligned,
        }
    }

    pub fn len(&self) -> usize {
        self.edges.len()
    }

    /// The table that its rows are of.
    pub fn table(&self) -> &RecordBatch {
        &self.table
    }

    /// The values of a column for these rows of the file: as they stand in the list when they were
    /// moved with the edges, else picked from the table.
    pub fn column(&self, column: usize, rows: Range<usize>) -> Result<ArrayRef, ArrowError> {
        let edges = self.edges.start + rows.start..self.edges.start + rows.end;
        if self.aligned == Some(column) {
            return Ok(Arc::new(self.order.aligned(edges)));
        }
        let table = self.table.column(column);
        let values = |(part, rows): (&Part, Range<usize>)| match (&part.others, &part.rest) {
            (Some(others), _) if self.aligned.is_some() => {
                Ok(Arc::new(others.slice(rows.start, rows.len())) as ArrayRef)
            }
            (_, Rest::Property(values)) => Ok(values.slice(rows.start, rows.len())),
            (_, Rest::Rows(all)) => take(table, &all.slice(rows.start, rows.len()), None),
            (_, Rest::Nothing) => Ok(table.slice(0, 0)),
        };
        let parts = self.order.parts(edges).map(values);
        let mut parts = parts.collect::<Result<Vec<_>, _>>()?;
        match parts.pop() {
            None => Ok(table.slice(0, 0)),
            Some(one) if parts.is_empty() => Ok(one),
            Some(last) => {
                parts.push(last);
                concat(&parts.iter().map(|part| &**part).collect::<Vec<_>>())
            }
        }
    }

    /// All rows of the file.
    pub fn rows(&self) -> Result<RecordBatch, ArrowError> {
        let columns = (0..self.table.num_columns()).map(|c| self.column(c, 0..self.len()));
        RecordBatch::try_new(self.table.schema(), columns.collect::<Result<_, _>>()?)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{RecordBatchOptions, StringArray, cast::AsArray, types::Int64Type};

    use super::*;

    /// Every piece of a list is the same whatever its parts are, also when some have no edge.
    #[test]
    fn a_file_can_have_edges_of_several_parts() {
        // vertex 10 has 3 edges, 11 none, 12 one and 13 the other 16
        let starts = vec![0, 3, 3, 4, 20];
        let aligned: Vec<i64> = [[10; 3].to_vec(), vec![12], vec![13; 16]].concat();
        let rows: Vec<u64> = (0..20).map(|i| i * 7 % 20).collect();
        let others: Vec<i64> = rows.iter().map(|row| -(*row as i64)).collect();
        let names: Vec<_> = rows.iter().map(|row| format!("edge {row}")).collect();
        let column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let table = |name, column| RecordBatch::try_from_iter([(name, column)]).unwrap();
        let ends = [
            ("src", column(vec![0; 20])),
            ("dst", column((-19..=0).rev().collect())),
        ];
        let ends = RecordBatch::try_from_iter(ends).unwrap();
        let weight = table("weight", column((0..20).map(|row| -row).collect()));
        let name = StringArray::from_iter_values((0..20).map(|row| format!("edge {row}")));
        let name = table("name", Arc::new(name));

        for cuts in [
            &[0, 20][..],
            &[0, 5, 5, 6, 20],
            &[0, 0, 19, 20, 20],
            &[0, 1, 2, 3, 20],
        ] {
            let list = |part: &dyn Fn(Range<usize>) -> Part| {
                let parts = cuts.windows(2).map(|cut| part(cut[0]..cut[1]));
                Arc::new(Order::new(starts.clone(), 10, parts))
            };
            let some = |of: Range<usize>| Int64Array::from(others[of].to_vec());
            let by_rows = |of: Range<usize>| Rest::Rows(rows[of].to_vec().into());
            let moved = list(&|of: Range<usize>| Part {
                others: Some(some(of.clone())),
                rest: Rest::Property(Arc::new(some(of))),
            });
            let picked = list(&|of: Range<usize>| Part {
                others: Some(some(of.clone())),
                rest: by_rows(of),
            });
            let rows_alone = list(&|of| Part {
                others: None,
                rest: by_rows(of),
            });
            for from in 0..=20 {
                for to in from..=20 {
                    for (order, name_too) in [(&moved, false), (&picked, true), (&rows_alone, true)]
                    {
                        let what = format!("{from}..{to} of {cuts:?}");
                        let file = |table: &RecordBatch, aligned| {
                            Listed::new(order.clone(), from..to, table.clone(), aligned)
                        };
                        let of_ends = file(&ends, Some(0));
                        assert_eq!(of_ends.len(), to - from);
                        let got = of_ends.rows().unwrap();
                        let numbers = |c: usize| got.column(c).as_primitive::<Int64Type>().values();
                        assert_eq!(numbers(0)[..], aligned[from..to], "{what}");
                        assert_eq!(numbers(1)[..], others[from..to], "{what}");
                        let got = file(&weight, None);
                        if to - from >= 2 {
                            let some = got.column(0, 1..to - from).unwrap();
                            let some = some.as_primitive::<Int64Type>();
                            assert_eq!(some.values()[..], others[from + 1..to], "{what}, not all");
                        }
                        let got = got.column(0, 0..to - from).unwrap();
                        let got = got.as_primitive::<Int64Type>();
                        assert_eq!(got.values()[..], others[from..to], "{what}");
                        if name_too {
                            let got = file(&name, None).column(0, 0..to - from).unwrap();
                            let got: Vec<_> = got.as_string::<i32>().iter().flatten().collect();
                            assert_eq!(got, names[from..to], "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn edges_without_a_property_have_their_ends() {
        let part = Part {
            others: Some(vec![5, 6].into()),
            rest: Rest::Nothing,
        };
        let order = Arc::new(Order::new(vec![0, 1, 2], 0, [part]));
        assert!(order.is_moved());
        let column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let ends = [("src", column(vec![1, 0])), ("dst", column(vec![6, 5]))];
        let ends = RecordBatch::try_from_iter(ends).unwrap();
        let got = Listed::new(order.clone(), 0..2, ends, Some(0))
            .rows()
            .unwrap();
        assert_eq!(
            got.column(1).as_primitive::<Int64Type>().values()[..],
            [5, 6]
        );
        let schema = Arc::new(arrow_schema::Schema::empty());
        let options = RecordBatchOptions::new().with_row_count(Some(2));
        let none = RecordBatch::try_new_with_options(schema, vec![], &options).unwrap();
        assert_eq!(Listed::new(order.clone(), 0..2, none, None).len(), 2);
        let order = Arc::into_inner(order).expect("no file has it any more");
        order.free(&Cores::default(), None);
    }
}
