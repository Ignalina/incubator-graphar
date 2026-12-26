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

//! The count files and the chunks of a graph, against its info files.
//!
//! The files of a vertex type or an adjacency list are listed once, so a chunk that is missing
//! or too many costs no look of its own, also on a store. The chunks that are there are read
//! side by side, each whole and once.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use arrow_array::{Array, Int64Array, RecordBatch, cast::AsArray, types::Int64Type};
use arrow_schema::{DataType as ArrowType, Schema};

use super::{ValidateOptions, ValidationIssue};
use crate::{
    cores::{Load, OPEN},
    format::format_for,
    general_params::{
        DST_INDEX_COL, EDGE_COUNT_FILE_PREFIX, LABELS_DIR, OFFSET_COL, SRC_INDEX_COL,
        VERTEX_INDEX_COL,
    },
    location::{Location, Reading, key},
    metadata::{EdgeInfo, PropertyGroup, VertexInfo},
    reader::edge_reader::{ends_schema, i64_col, offset_schema},
    types::{AdjListType, DataType, FileType},
};

/// Chunk files by their part (0 for a folder without parts) and number.
type Chunks = BTreeMap<(u64, u64), PathBuf>;

/// The columns a chunk must have. A column without a type can have any.
type Columns = Vec<(String, Option<ArrowType>)>;

struct Check<'a> {
    at: &'a Location,
    opts: &'a ValidateOptions,
    issues: Vec<ValidationIssue>,
}

/// A chunk that is there, and what must be in it.
struct Chunk<'a> {
    path: PathBuf,
    file_type: &'a FileType,
    columns: &'a Columns,
    /// `None` when the check of `holds` looks at the rows.
    rows: Option<u64>,
    holds: Holds,
}

enum Holds {
    /// The properties of the vertices from `first`.
    Vertices { first: u64 },
    /// The ends of edges of a part.
    Ends { part: u64 },
    /// The offsets of a part of `vertices` vertices and `edges` edges.
    Offsets { vertices: u64, edges: Option<u64> },
    /// Columns of which only the type and the rows are known.
    Values,
}

/// The adjacency list a chunk is of.
struct List<'a> {
    adj_type: &'a AdjListType,
    /// The vertices in a full part.
    part_size: u64,
    /// The number of vertices of the source and the destination type, when known.
    vertices: (Option<u64>, Option<u64>),
}

/// Check the files of a vertex type. Gives its vertex count too.
pub(super) fn vertex(
    at: &Location,
    vi: &VertexInfo,
    opts: &ValidateOptions,
) -> (Vec<ValidationIssue>, Option<u64>) {
    let mut check = Check::new(at, opts);
    let count = check.count(&vi.vertex_count_path());
    if vi.chunk_size == 0 {
        return (check.issues, count);
    }
    let Some(files) = check.list(Path::new(&vi.prefix)) else {
        return (check.issues, count);
    };
    let needed = count.map(|n| vi.chunk_count(n));
    // a label that can be no column is an issue of the info file
    let labels = vi
        .labels
        .iter()
        .filter(|l| !l.is_empty() && !l.contains(';'))
        .map(|l| (l.clone(), Some(ArrowType::Boolean)));
    let labels: Columns = labels.collect();
    let parquet = FileType::Parquet;
    let mut folders = Vec::new();
    if !labels.is_empty() {
        let folder = Path::new(&vi.prefix).join(LABELS_DIR);
        folders.push(("vertex labels", folder, &parquet, labels, false));
    }
    for group in &vi.property_groups {
        let folder = vi.group_path(group);
        folders.push((
            "vertex chunk",
            folder,
            &group.file_type,
            columns(group),
            true,
        ));
    }
    let mut chunks = Vec::new();
    for (what, folder, file_type, columns, properties) in &folders {
        let found = check.chunks(&files, folder, file_type, false, what);
        check.compare(&found, 0, needed, folder, what, "chunk");
        let Some(n) = count else { continue };
        let there = found.into_iter().filter(|((_, i), _)| Some(*i) < needed);
        chunks.extend(there.map(|((_, i), path)| {
            let first = i * vi.chunk_size;
            Chunk {
                path,
                file_type,
                columns,
                rows: Some(vi.chunk_size.min(n - first)),
                holds: match properties {
                    true => Holds::Vertices { first },
                    false => Holds::Values,
                },
            }
        }));
    }
    check.read(&chunks, None);
    (check.issues, count)
}

/// Check the files of every list of an edge type, whose two vertex types have `vertices`
/// vertices.
pub(super) fn edge(
    at: &Location,
    ei: &EdgeInfo,
    opts: &ValidateOptions,
    vertices: (Option<u64>, Option<u64>),
) -> Vec<ValidationIssue> {
    let mut check = Check::new(at, opts);
    if ei.chunk_size == 0 || ei.src_chunk_size == 0 || ei.dst_chunk_size == 0 {
        return check.issues;
    }
    for adj in &ei.adj_lists {
        // a list that is no list is an issue of the info file
        if let Ok(adj_type) = adj.adj_list_type() {
            check.list_of(ei, &adj_type, &adj.file_type, vertices);
        }
    }
    check.issues
}

impl<'a> Check<'a> {
    fn new(at: &'a Location, opts: &'a ValidateOptions) -> Self {
        Self {
            at,
            opts,
            issues: Vec::new(),
        }
    }

    fn error(&mut self, what: impl Into<String>, rel: &Path) {
        let issue = ValidationIssue::error_at(what, self.at.name(rel));
        self.issues.push(issue);
    }

    fn warn(&mut self, what: impl Into<String>, rel: &Path) {
        let issue = ValidationIssue::warn_at(what, self.at.name(rel));
        self.issues.push(issue);
    }

    fn missing(&mut self, what: impl Into<String>, rel: &Path) {
        match self.opts.require_chunks {
            true => self.error(what, rel),
            false => self.warn(what, rel),
        }
    }

    /// The number in a count file.
    fn count(&mut self, rel: &Path) -> Option<u64> {
        match self.at.count_if_any(rel) {
            Ok(Some(n)) => return Some(n),
            Ok(None) => self.missing("the count file is missing", rel),
            Err(e) => self.error(e.to_string(), rel),
        }
        None
    }

    /// Every file below a folder.
    fn list(&mut self, folder: &Path) -> Option<Vec<String>> {
        match self.at.files(folder) {
            Ok(files) => Some(files),
            Err(e) => {
                self.error(format!("cannot list the files: {e}"), folder);
                None
            }
        }
    }

    /// Those of `files` that are chunks in `folder`, or in its folders `part<N>`.
    fn chunks(
        &mut self,
        files: &[String],
        folder: &Path,
        file_type: &FileType,
        parts: bool,
        what: &str,
    ) -> Chunks {
        let folder = key(folder) + "/";
        let mut found = Chunks::new();
        for file in files {
            let Some(inside) = file.strip_prefix(&folder) else {
                continue;
            };
            let (part, name) = match inside.split_once('/') {
                Some((part, name)) if parts => match number(part, "part") {
                    Some(part) => (part, name),
                    None => {
                        let what = format!("{what}: unexpected folder `{part}` (not a partN)");
                        self.warn(what, Path::new(file));
                        continue;
                    }
                },
                None if !parts => (0, inside),
                // a folder in a folder of chunks is another group's
                Some(_) => continue,
                None => {
                    let what = format!("{what}: unexpected file `{inside}` (not in a partN)");
                    self.warn(what, Path::new(file));
                    continue;
                }
            };
            let older = || {
                let end = format!(".{}", file_type.extension());
                number(name.strip_suffix(&end)?, "chunk").filter(|_| self.opts.legacy_extensions)
            };
            match number(name, "chunk").or_else(older) {
                Some(i) => {
                    found.entry((part, i)).or_insert_with(|| file.into());
                }
                None => {
                    let what = format!("{what}: unexpected file `{name}` (not a chunkN file)");
                    self.warn(what, Path::new(file));
                }
            }
        }
        found
    }

    /// Compare the files called `<name><N>` of one part with the number needed. When that is
    /// not known, they must have no gap.
    fn compare(
        &mut self,
        found: &Chunks,
        part: u64,
        needed: Option<u64>,
        folder: &Path,
        what: &str,
        name: &str,
    ) {
        let there = || found.range((part, 0)..=(part, u64::MAX)).map(|(k, _)| k.1);
        let needed = needed.unwrap_or_else(|| there().next_back().map_or(1, |last| last + 1));
        let right = there().take_while(|i| *i < needed).count() as u64;
        if right == 0 && needed > 0 {
            let what = format!("{what}: all {needed} files `{name}<N>` are missing");
            self.missing(what, folder);
        } else if right < needed {
            // at most `right + 3` steps, however large a damaged count file says `needed` is
            let mut there = there().peekable();
            let gaps = (0..needed).filter(|i| there.next_if_eq(i).is_none());
            let names: Vec<_> = gaps.take(3).map(|i| format!("`{name}{i}`")).collect();
            let more = match needed - right - names.len() as u64 {
                0 => String::new(),
                n => format!(" and {n} more"),
            };
            let what = format!("{what}: missing {}{more}", names.join(", "));
            self.missing(what, folder);
        }
        let many: Vec<_> = there().skip(right as usize).collect();
        if let Some(i) = many.first() {
            let path = &found[&(part, *i)];
            let what = format!("{what}: `{name}{i}` is more than the {needed} needed");
            self.error(what, path);
        }
    }

    /// Check one adjacency list: its count files, its ends, its offsets and its properties.
    fn list_of(
        &mut self,
        ei: &EdgeInfo,
        adj_type: &AdjListType,
        file_type: &FileType,
        vertices: (Option<u64>, Option<u64>),
    ) {
        let folder = ei.list_path(adj_type);
        let count_path = ei.vertex_count_path(adj_type);
        let here = self.count(&count_path);
        let of_type = match adj_type.aligned_by_src() {
            true => vertices.0,
            false => vertices.1,
        };
        if let (Some(here), Some(of_type)) = (here, of_type)
            && here != of_type
        {
            let what = format!("{here} vertices, but their vertex type has {of_type}");
            self.error(what, &count_path);
        }
        let Some(files) = self.list(&folder) else {
            return;
        };
        let aligned = of_type.or(here);
        let parts = aligned.map(|n| ei.vertex_chunk_count(adj_type, n));
        let edges = self.edge_counts(&files, ei, adj_type, parts);

        let (ends, offsets) = (columns_of(&ends_schema()), columns_of(&offset_schema()));
        let mut folders = vec![("edge adj_list", ei.adj_list_path(adj_type), file_type, ends)];
        for group in &ei.property_groups {
            let folder = ei.group_path(adj_type, group);
            folders.push(("edge property", folder, &group.file_type, columns(group)));
        }
        let mut chunks = Vec::new();
        for (i, (what, folder, file_type, columns)) in folders.iter().enumerate() {
            let found = self.chunks(&files, folder, file_type, true, what);
            self.parts(&found, &edges, parts, ei.chunk_size, folder, what);
            for ((part, n), path) in found {
                let first = n.saturating_mul(ei.chunk_size);
                let Some(left) = edges.get(&part).and_then(|e| e.checked_sub(first)) else {
                    continue;
                };
                if left > 0 {
                    chunks.push(Chunk {
                        path,
                        file_type,
                        columns,
                        rows: Some(left.min(ei.chunk_size)),
                        holds: match i {
                            0 => Holds::Ends { part },
                            _ => Holds::Values,
                        },
                    });
                }
            }
        }

        let folder = ei.offset_path(adj_type);
        let part_size = ei.vertex_chunk_size(adj_type);
        if adj_type.is_ordered() {
            let what = "edge offset";
            let found = self.chunks(&files, &folder, file_type, false, what);
            self.compare(&found, 0, parts, &folder, what, "chunk");
            for ((_, part), path) in found {
                let first = part.saturating_mul(part_size);
                let Some(left) = aligned.and_then(|n| n.checked_sub(first)) else {
                    continue;
                };
                if left > 0 {
                    let holds = Holds::Offsets {
                        vertices: left.min(part_size),
                        edges: edges.get(&part).copied(),
                    };
                    chunks.push(Chunk {
                        path,
                        file_type,
                        columns: &offsets,
                        rows: None,
                        holds,
                    });
                }
            }
        } else if files.iter().any(|f| f.starts_with(&(key(&folder) + "/"))) {
            let list = adj_type.dir_name();
            let what = format!("offsets of an unordered adjacency list ({list})");
            self.warn(what, &folder);
        }
        let list = List {
            adj_type,
            part_size,
            vertices: match adj_type.aligned_by_src() {
                true => (aligned, vertices.1),
                false => (vertices.0, aligned),
            },
        };
        self.read(&chunks, Some(&list));
    }

    /// The number of edges of every part whose count file is there and right.
    fn edge_counts(
        &mut self,
        files: &[String],
        ei: &EdgeInfo,
        adj_type: &AdjListType,
        parts: Option<u64>,
    ) -> BTreeMap<u64, u64> {
        let folder = ei.list_path(adj_type);
        let inside = key(&folder) + "/";
        let mut found = Chunks::new();
        for file in files {
            let name = file.strip_prefix(&inside);
            if let Some(part) = name.and_then(|n| number(n, EDGE_COUNT_FILE_PREFIX)) {
                found.insert((0, part), file.into());
            }
        }
        let name = EDGE_COUNT_FILE_PREFIX;
        self.compare(&found, 0, parts, &folder, "edge count", name);
        let right = found.into_iter().map(|((_, part), path)| (part, path));
        let right: Vec<_> = right
            .filter(|(part, _)| parts.is_none_or(|n| *part < n))
            .collect();
        let load = Load::even(right.len(), OPEN);
        let read = self
            .at
            .par_map(load, None, |i| Ok(self.at.read_count(&right[i].1)));
        let mut counts = BTreeMap::new();
        for ((part, path), count) in right.iter().zip(read.unwrap_or_default()) {
            match count {
                Ok(n) => {
                    counts.insert(*part, n);
                }
                Err(e) => self.error(e.to_string(), path),
            }
        }
        counts
    }

    /// Compare the chunks in the parts of a list with the number of edges of each part.
    fn parts(
        &mut self,
        found: &Chunks,
        edges: &BTreeMap<u64, u64>,
        parts: Option<u64>,
        chunk_size: u64,
        folder: &Path,
        what: &str,
    ) {
        let needed = edges.values().filter(|n| **n > 0).count();
        if found.is_empty() && needed > 0 {
            let what = format!("{what}: the chunks of all {needed} parts are missing");
            return self.missing(what, folder);
        }
        let there = found.keys().map(|k| k.0);
        let all: BTreeSet<u64> = edges.keys().copied().chain(there).collect();
        for part in all {
            let beyond = parts.filter(|n| part >= *n).map(|_| 0);
            let needed = edges.get(&part).map(|n| n.div_ceil(chunk_size)).or(beyond);
            let folder = folder.join(format!("part{part}"));
            self.compare(found, part, needed, &folder, what, "chunk");
        }
    }

    /// Read the chunks and check what they hold.
    fn read(&mut self, chunks: &[Chunk], list: Option<&List>) {
        if !self.opts.read_chunks {
            return;
        }
        let is_orc = |c: &&Chunk| *c.file_type == FileType::Orc;
        if cfg!(not(feature = "orc"))
            && let Some(chunk) = chunks.iter().find(is_orc)
        {
            let what = "ORC chunks are not read: graphar is built without the feature `orc`";
            self.warn(what, &chunk.path);
        }
        // a format that no one registered is an issue of the info file
        let readable =
            |c: &&Chunk| (cfg!(feature = "orc") || !is_orc(c)) && format_for(c.file_type).is_ok();
        let chunks: Vec<_> = chunks.iter().filter(readable).collect();
        // 8 bytes a row; where the number of rows is not known here, enough for a thread
        let size = |chunk: &&Chunk| OPEN + chunk.rows.unwrap_or(1 << 14).saturating_mul(8);
        let load = Load::of(chunks.iter().map(size));
        let checked = self
            .at
            .par_map(load, None, |i| Ok(self.chunk(chunks[i], list)));
        // the last vertex of the chunk before, in the same part
        let mut before: Option<(u64, i64)> = None;
        for (chunk, (issues, ends)) in chunks.iter().zip(checked.unwrap_or_default()) {
            self.issues.extend(issues);
            let (Holds::Ends { part }, Some((first, last))) = (&chunk.holds, ends) else {
                continue;
            };
            if let Some((p, v)) = before
                && p == *part
                && first < v
                && list.is_some_and(|l| l.adj_type.is_ordered())
            {
                self.error(not_sorted(first, v), &chunk.path);
            }
            before = Some((*part, last));
        }
    }

    /// Read one chunk. Gives what is wrong in it and, of the ends of edges, the first and the
    /// last vertex the list is aligned by.
    fn chunk(
        &self,
        chunk: &Chunk,
        list: Option<&List>,
    ) -> (Vec<ValidationIssue>, Option<(i64, i64)>) {
        let mut check = Check::new(self.at, self.opts);
        let ends = check.look_into(chunk, list);
        (check.issues, ends)
    }

    fn look_into(&mut self, chunk: &Chunk, list: Option<&List>) -> Option<(i64, i64)> {
        let path = &chunk.path;
        // the types of a format that has its own are to be seen as they are
        let own_types = matches!(chunk.file_type, FileType::Parquet | FileType::Orc);
        let declared = chunk.columns.iter().filter(|_| !own_types);
        let declared = declared.map(|(name, ty)| {
            let ty = ty.clone().unwrap_or(ArrowType::Utf8);
            arrow_schema::Field::new(name, ty, true)
        });
        let declared = Schema::new(declared.collect::<Vec<_>>());
        let how = Reading {
            declared: &declared,
            csv: &self.opts.csv,
        };
        let batches = match self.at.read_chunk(path, chunk.file_type, how) {
            Ok(batches) => batches,
            Err(e) => {
                self.error(format!("the chunk cannot be read: {e}"), path);
                return None;
            }
        };
        let rows: u64 = batches.iter().map(|b| b.num_rows() as u64).sum();
        if let Some(needed) = chunk.rows
            && rows != needed
        {
            self.error(format!("{rows} rows, {needed} needed"), path);
        }
        // a file without a row can give no batch
        let Some(first) = batches.first() else {
            if let Holds::Offsets { vertices, .. } = &chunk.holds {
                self.error(format!("0 rows, {} needed", vertices + 1), path);
            }
            return None;
        };
        if !self.columns(&first.schema(), chunk) {
            return None;
        }
        match &chunk.holds {
            Holds::Vertices { first } => self.vertex_index(&batches, *first, path),
            Holds::Ends { part } => return self.ends(&batches, *part, list?, path),
            Holds::Offsets { vertices, edges } => {
                self.offsets(&batches, *vertices, *edges, list?.part_size, path);
            }
            Holds::Values => {}
        }
        None
    }

    /// Whether a chunk with these columns has those it must have.
    fn columns(&mut self, found: &Schema, chunk: &Chunk) -> bool {
        let before = self.issues.len();
        for (name, needed) in chunk.columns {
            let Ok(field) = found.field_with_name(name) else {
                self.error(format!("no column `{name}`"), &chunk.path);
                continue;
            };
            let Some(needed) = needed else { continue };
            let found = field.data_type();
            if matches!(chunk.holds, Holds::Offsets { .. }) && *found == ArrowType::Int32 {
                let what = "the offsets are Int32, as in an older layout, not Int64";
                let issue = ValidationIssue::warn_at(what, self.at.name(&chunk.path));
                self.issues.insert(before, issue);
            } else if !same_type(found, needed) {
                let what = format!("column `{name}` is {found}, not {needed}");
                self.error(what, &chunk.path);
            }
        }
        let errors = self.issues[before..].iter();
        let right = errors
            .filter(|i| i.severity == super::Severity::Error)
            .count()
            == 0;
        for field in found.fields() {
            let name = field.name();
            let reserved = [VERTEX_INDEX_COL, SRC_INDEX_COL, DST_INDEX_COL, OFFSET_COL];
            if !reserved.contains(&name.as_str()) && chunk.columns.iter().all(|c| c.0 != *name) {
                let what = format!("column `{name}` is not in the info file");
                self.warn(what, &chunk.path);
            }
        }
        right
    }

    /// The vertex index of a vertex chunk counts on from its first vertex.
    fn vertex_index(&mut self, batches: &[RecordBatch], first: u64, path: &Path) {
        let mut next = first as i64;
        for batch in batches {
            if batch.column_by_name(VERTEX_INDEX_COL).is_none() {
                let what = format!("no column `{VERTEX_INDEX_COL}`, as in an older layout");
                return self.warn(what, path);
            }
            let Some(index) = self.numbers(batch, VERTEX_INDEX_COL, path) else {
                return;
            };
            let wrong = index.values().iter().zip(next..).find(|(v, n)| **v != *n);
            if let Some((found, needed)) = wrong {
                let what = format!("`{VERTEX_INDEX_COL}` is {found}, {needed} needed");
                return self.error(what, path);
            }
            next += batch.num_rows() as i64;
        }
    }

    /// The ends of edges: vertices that are there, in the right part and in order. Each kind of
    /// fault is told once.
    fn ends(
        &mut self,
        batches: &[RecordBatch],
        part: u64,
        list: &List,
        path: &Path,
    ) -> Option<(i64, i64)> {
        let mut first = None;
        let mut last = None;
        let (mut strange, mut misplaced, mut unsorted) = (None, None, None);
        for batch in batches {
            let src = self.numbers(batch, SRC_INDEX_COL, path)?;
            let dst = self.numbers(batch, DST_INDEX_COL, path)?;
            let sides = [
                ("source", src.values(), list.vertices.0),
                ("destination", dst.values(), list.vertices.1),
            ];
            for (side, values, count) in sides {
                let limit = count.unwrap_or(i64::MAX as u64);
                let wrong = values
                    .iter()
                    .find(|v| u64::try_from(**v).map_or(true, |v| v >= limit));
                if let Some(v) = wrong {
                    strange.get_or_insert((side, *v, count));
                }
            }
            let aligned = match list.adj_type.aligned_by_src() {
                true => src.values(),
                false => dst.values(),
            };
            let size = list.part_size;
            let here = |v: i64| u64::try_from(v).is_ok_and(|v| v / size == part);
            // a vertex that is not there is told above, not here again
            let total = match list.adj_type.aligned_by_src() {
                true => list.vertices.0,
                false => list.vertices.1,
            };
            let real = |v: i64| u64::try_from(v).is_ok_and(|v| total.is_none_or(|n| v < n));
            if let Some(v) = aligned.iter().find(|v| real(**v) && !here(**v)) {
                misplaced.get_or_insert(*v);
            }
            for v in aligned.iter() {
                if let Some(before) = last
                    && *v < before
                {
                    unsorted.get_or_insert((*v, before));
                }
                last = Some(*v);
            }
            first = first.or(aligned.first().copied());
        }
        if let Some((side, v, count)) = strange {
            let what = match count {
                Some(n) => format!("there is no vertex {v} among the {n} of the {side} type"),
                None => format!("there is no vertex {v} of the {side} type"),
            };
            self.error(what, path);
        }
        if let Some(v) = misplaced {
            let right = v as u64 / list.part_size;
            let what = format!("vertex {v} stands in part{part}, not in its part{right}");
            self.error(what, path);
        }
        if list.adj_type.is_ordered()
            && misplaced.is_none()
            && let Some((v, before)) = unsorted
        {
            self.error(not_sorted(v, before), path);
        }
        Some((first?, last?))
    }

    /// The offsets of a part: one more than its vertices, from 0 up to its edges.
    fn offsets(
        &mut self,
        batches: &[RecordBatch],
        vertices: u64,
        edges: Option<u64>,
        part_size: u64,
        path: &Path,
    ) {
        let mut all: Vec<i64> = Vec::new();
        for batch in batches {
            let Some(values) = self.numbers(batch, OFFSET_COL, path) else {
                return;
            };
            all.extend_from_slice(values.values());
        }
        let (rows, needed) = (all.len() as u64, vertices + 1);
        let end = all.get(vertices as usize);
        if rows == part_size + 1
            && rows > needed
            && all[vertices as usize..].iter().all(|v| Some(v) == end)
        {
            let what = format!("{needed} offsets needed, padded to {rows} as in an older layout");
            self.warn(what, path);
        } else if rows != needed {
            self.error(format!("{rows} rows, {needed} needed"), path);
        }
        if let Some(first) = all.first().filter(|v| **v != 0) {
            self.error(
                format!("the first offset starts at {first}, not at 0"),
                path,
            );
        }
        let down = all.windows(2).find(|w| w[1] < w[0]);
        if let Some(w) = down {
            self.error(format!("offset {} after {}", w[1], w[0]), path);
        } else if let (Some(last), Some(edges)) = (all.last(), edges)
            && u64::try_from(*last).ok() != Some(edges)
        {
            let what = format!("the last offset is {last}, but the part has {edges} edges");
            self.error(what, path);
        }
    }

    /// A column of whole numbers, with one in every row.
    fn numbers(&mut self, batch: &RecordBatch, name: &str, path: &Path) -> Option<Int64Array> {
        let column = batch.column_by_name(name)?;
        if let Some(numbers) = column.as_primitive_opt::<Int64Type>()
            && numbers.null_count() == 0
        {
            return Some(numbers.clone());
        }
        match i64_col(batch, name) {
            Ok(numbers) => Some(numbers),
            Err(e) => {
                self.error(e.to_string(), path);
                None
            }
        }
    }
}

fn not_sorted(v: i64, before: i64) -> String {
    format!("vertex {v} after {before} in an ordered list")
}

/// The number in `<name><N>`.
fn number(text: &str, name: &str) -> Option<u64> {
    let digits = text.strip_prefix(name)?;
    // `parse` takes a sign, and `chunk01` is no name of chunk 1
    let n: u64 = digits.parse().ok()?;
    (n.to_string() == digits).then_some(n)
}

fn columns_of(schema: &Schema) -> Columns {
    let fields = schema.fields().iter();
    let of = fields.map(|f| (f.name().clone(), Some(f.data_type().clone())));
    of.collect()
}

fn columns(group: &PropertyGroup) -> Columns {
    let schema = group.arrow_schema();
    let mut columns = columns_of(&schema);
    for (column, p) in columns.iter_mut().zip(&group.properties) {
        // the user knows what a type of the user is
        let own = |t: &DataType| matches!(t, DataType::UserDefined(_));
        if own(&p.data_type) || matches!(&p.data_type, DataType::List(item) if own(item)) {
            column.1 = None;
        }
    }
    columns
}

/// Whether two types hold the same values, in whichever of Arrow's forms.
fn same_type(a: &ArrowType, b: &ArrowType) -> bool {
    use ArrowType::*;
    let text = |t: &ArrowType| matches!(t, Utf8 | LargeUtf8 | Utf8View);
    let item = |t: &ArrowType| match t {
        List(f) | LargeList(f) | ListView(f) | LargeListView(f) | FixedSizeList(f, _) => {
            Some(f.data_type().clone())
        }
        _ => None,
    };
    match (a, b) {
        (Dictionary(_, value), _) => same_type(value, b),
        (Timestamp(..), Timestamp(..)) => true,
        (Time32(_) | Time64(_), Time32(_) | Time64(_)) => true,
        _ if text(a) && text(b) => true,
        _ => match (item(a), item(b)) {
            (Some(a), Some(b)) => same_type(&a, &b),
            _ => a == b,
        },
    }
}
