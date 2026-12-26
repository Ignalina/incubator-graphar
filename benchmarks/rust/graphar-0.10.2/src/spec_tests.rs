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

//! On-disk layout tests against the Apache GraphAr `gar/v1` layout as the
//! upstream C++, Java and Spark libraries write it: extensionless `chunk<N>`
//! files, the reserved `_graphAr*` column names, and the `vertex_count` /
//! `edge_count<N>` files. The `upstream_*` tests read the upstream `testing`
//! data from `GAR_TEST_DATA`, or from a `testing` checkout in the crate, and skip when
//! neither is present.

#[cfg(test)]
mod layout {
    use std::{path::Path, sync::Arc};

    use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType as ArrowDataType, Field, Schema};
    use object_store::memory::InMemory;
    use tempfile::tempdir;

    use crate::{
        DST_INDEX_COL, Location, OFFSET_COL, SRC_INDEX_COL, VERTEX_INDEX_COL, io,
        metadata::{AdjListInfo, EdgeInfo, Property, PropertyGroup, VertexInfo},
        property,
        reader::{EdgeReader, VertexReader, vertex_reader::VertexChunkIter},
        storage::ChunkStore,
        types::{AdjListType, DataType, FileType},
        validate::{Severity, ValidateOptions, validate_edge_info, validate_vertex_info},
        writer::{
            Edge, EdgesBuilder, PropertyValue, Vertex, VerticesBuilder, write_edge_table,
            write_vertex_table,
        },
    };

    fn person(chunk: u64) -> VertexInfo {
        VertexInfo::new("person", chunk)
            .with_property_group(PropertyGroup::new(
                vec![Property::new("id", DataType::Int64).primary()],
                FileType::Parquet,
            ))
            .with_property_group(PropertyGroup::new(
                vec![Property::new("name", DataType::String)],
                FileType::Parquet,
            ))
    }

    fn knows(vchunk: u64, echunk: u64, ordered: bool) -> EdgeInfo {
        EdgeInfo::new("person", "knows", "person", echunk, vchunk, vchunk, false).with_adj_list(
            AdjListInfo {
                ordered,
                aligned_by: "src".into(),
                file_type: FileType::Parquet,
                prefix: None,
            },
        )
    }

    fn i64s(b: &RecordBatch, col: &str) -> Vec<i64> {
        b.column_by_name(col)
            .unwrap_or_else(|| panic!("column {col} missing in {:?}", b.schema()))
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec()
    }

    fn concat_i64(batches: &[RecordBatch], col: &str) -> Vec<i64> {
        batches.iter().flat_map(|b| i64s(b, col)).collect()
    }

    fn dump_people(base: &Path, n: i64, chunk: u64) -> VertexInfo {
        let vi = person(chunk);
        let mut vb = VerticesBuilder::new(vi.clone(), base);
        for i in 0..n {
            vb.add_vertex(
                Vertex::new()
                    .add_property("id", PropertyValue::Int64(1000 + i))
                    .add_property("name", PropertyValue::String(format!("p{i}"))),
            );
        }
        vb.dump().unwrap();
        vi
    }

    #[test]
    fn info_files_indent_sequences_like_upstream() {
        // The C++ YAML reader needs block sequences indented under their key,
        // the way the upstream info files are written.
        let dir = tempdir().unwrap();
        let p = dir.path().join("person.vertex.yml");
        VertexInfo::new("person", 100)
            .with_property_group(PropertyGroup::new(
                vec![Property::new("id", DataType::Int64).primary()],
                FileType::Parquet,
            ))
            .save(&p)
            .unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        let expected = "type: person
chunk_size: 100
prefix: vertex/person/
property_groups:
  - properties:
      - name: id
        data_type: int64
        is_primary: true
        is_nullable: false
    file_type: parquet
version: gar/v1
";
        assert_eq!(text, expected);
        assert_eq!(VertexInfo::load(&p).unwrap().property_groups.len(), 1);

        let g = dir.path().join("g.graph.yml");
        crate::metadata::GraphInfo::new("g", "")
            .with_vertex("person.vertex.yml")
            .save(&g)
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&g).unwrap(),
            "name: g\nvertices:\n  - person.vertex.yml\nversion: gar/v1\n"
        );
    }

    #[test]
    fn empty_graph_prefix_is_not_written() {
        // The C++ YAML reader rejects `prefix: ''`; an empty prefix is
        // omitted, which upstream reads as "relative to the info file".
        let dir = tempdir().unwrap();
        let p = dir.path().join("g.graph.yml");
        crate::metadata::GraphInfo::new("g", "")
            .with_vertex("v.vertex.yml")
            .save(&p)
            .unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(!text.contains("prefix"), "{text}");
        assert!(!text.contains("''"), "{text}");
        assert_eq!(crate::metadata::GraphInfo::load(&p).unwrap().prefix, "");
    }

    #[test]
    fn chunk_paths_are_extensionless() {
        let vi = person(10);
        assert_eq!(
            vi.chunk_path(&vi.property_groups[1], 3).to_str().unwrap(),
            "vertex/person/name/chunk3"
        );
        let ei = knows(10, 4, true);
        let t = AdjListType::OrderedBySource;
        assert_eq!(
            ei.adj_list_chunk_path(&t, 2, 1).unwrap().to_str().unwrap(),
            "edge/person_knows_person/ordered_by_source/adj_list/part2/chunk1"
        );
        assert_eq!(
            ei.offset_chunk_path(&t, 2).unwrap().to_str().unwrap(),
            "edge/person_knows_person/ordered_by_source/offset/chunk2"
        );
    }

    #[test]
    fn count_file_paths_match_upstream() {
        let vi = person(10);
        assert_eq!(
            vi.vertex_count_path().to_str().unwrap(),
            "vertex/person/vertex_count"
        );
        let ei = knows(10, 4, true);
        let t = AdjListType::OrderedBySource;
        assert_eq!(
            ei.vertex_count_path(&t).to_str().unwrap(),
            "edge/person_knows_person/ordered_by_source/vertex_count"
        );
        assert_eq!(
            ei.edge_count_path(&t, 7).to_str().unwrap(),
            "edge/person_knows_person/ordered_by_source/edge_count7"
        );
    }

    #[test]
    fn vertex_dump_writes_index_column_and_count() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let vi = dump_people(base, 25, 10);

        // Count file: 8 bytes, little-endian int64, as upstream writes it.
        let raw = std::fs::read(base.join("vertex/person/vertex_count")).unwrap();
        assert_eq!(raw, 25i64.to_le_bytes().to_vec());
        assert_eq!(
            io::read_count(base.join(vi.vertex_count_path())).unwrap(),
            25
        );

        // Every group's chunk carries the absolute _graphArVertexIndex.
        let chunk2 =
            io::read_chunk(base.join("vertex/person/name/chunk2"), &FileType::Parquet).unwrap();
        assert_eq!(
            concat_i64(&chunk2, VERTEX_INDEX_COL),
            (20..25).collect::<Vec<_>>()
        );

        // open() takes the count from the file; read_merged keeps one index column.
        let vr = VertexReader::open(vi, base).unwrap();
        assert_eq!(vr.vertex_count(), 25);
        let merged = vr.read_merged().unwrap();
        assert_eq!(merged.num_rows(), 25);
        let names: Vec<_> = merged
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, vec![VERTEX_INDEX_COL, "id", "name"]);
    }

    #[test]
    fn edge_dump_uses_reserved_column_names_and_counts() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let ei = knows(10, 4, true);
        let t = AdjListType::OrderedBySource;
        let mut eb = EdgesBuilder::new(ei.clone(), base, t.clone(), 25);
        for i in 0..24i64 {
            eb.add_edge(Edge::new(i, (i * 7) % 25));
        }
        eb.dump().unwrap();

        let adj = io::read_chunk(
            base.join("edge/person_knows_person/ordered_by_source/adj_list/part0/chunk0"),
            &FileType::Parquet,
        )
        .unwrap();
        let schema = adj[0].schema();
        assert_eq!(schema.field(0).name(), SRC_INDEX_COL);
        assert_eq!(schema.field(1).name(), DST_INDEX_COL);
        let off = io::read_chunk(
            base.join("edge/person_knows_person/ordered_by_source/offset/chunk0"),
            &FileType::Parquet,
        )
        .unwrap();
        assert_eq!(off[0].schema().field(0).name(), OFFSET_COL);

        let root = base.join("edge/person_knows_person/ordered_by_source");
        assert_eq!(io::read_count(root.join("vertex_count")).unwrap(), 25);
        let per_part: Vec<u64> = (0..3)
            .map(|p| io::read_count(root.join(format!("edge_count{p}"))).unwrap())
            .collect();
        assert_eq!(per_part, vec![10, 10, 4]);

        let er = EdgeReader::open(ei, base, &t).unwrap();
        let (offsets, indices) = er.read_csr(&t).unwrap();
        assert_eq!(offsets.len(), 26);
        assert_eq!(*offsets.last().unwrap(), 24);
        for v in 0..24usize {
            let row = &indices[offsets[v] as usize..offsets[v + 1] as usize];
            assert_eq!(row, &[((v as i64) * 7) % 25]);
        }
    }

    #[test]
    fn padded_offset_chunk_is_read() {
        // The GraphAr C++ table writer (EdgeChunkWriter::SortAndWriteAdjListTable)
        // pads the last vertex chunk's offsets to chunk_size + 1 rows; the
        // extra rows repeat the final offset.
        let dir = tempdir().unwrap();
        let base = dir.path();
        let ei = knows(10, 4, true);
        let t = AdjListType::OrderedBySource;
        let mut eb = EdgesBuilder::new(ei.clone(), base, t.clone(), 25);
        for i in 0..24i64 {
            eb.add_edge(Edge::new(i, (i * 7) % 25));
        }
        eb.dump().unwrap();
        let path = base.join(ei.offset_chunk_path(&t, 2).unwrap());
        let mut off = concat_i64(
            &io::read_chunk(&path, &FileType::Parquet).unwrap(),
            OFFSET_COL,
        );
        assert_eq!(off.len(), 6);
        let last = *off.last().unwrap();
        off.resize(11, last);
        let schema = Arc::new(Schema::new(vec![Field::new(
            OFFSET_COL,
            ArrowDataType::Int64,
            false,
        )]));
        let b = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(off))]).unwrap();
        io::write_chunk(&path, &[b], &FileType::Parquet).unwrap();

        let (offsets, indices) = EdgeReader::open(ei, base, &t)
            .unwrap()
            .read_csr(&t)
            .unwrap();
        assert_eq!(offsets.len(), 26);
        assert_eq!(indices.len(), 24);
    }

    /// Overwrite every file under `dir` but the count files and the offset chunks with
    /// garbage: a call that still answers right has opened none of them. Returns how many.
    fn damage_all_but_offsets(dir: &Path) -> usize {
        let mut damaged = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            if path.is_dir() {
                if name != "offset" {
                    damaged += damage_all_but_offsets(&path);
                }
            } else if name != "vertex_count" && !name.starts_with("edge_count") {
                std::fs::write(&path, b"damaged").unwrap();
                damaged += 1;
            }
        }
        damaged
    }

    /// `n` vertices in chunks of 10, vertex `i` with `i % 4` edges, ordered by source.
    fn dump_fans(base: &Path, n: u64) -> (EdgeInfo, Vec<u64>) {
        let ei = knows(10, 4, true);
        let mut eb = EdgesBuilder::new(ei.clone(), base, AdjListType::OrderedBySource, n);
        let want: Vec<u64> = (0..n).map(|v| v % 4).collect();
        for v in 0..n {
            for d in 0..want[v as usize] {
                eb.add_edge(Edge::new(v as i64, d as i64));
            }
        }
        eb.dump().unwrap();
        (ei, want)
    }

    #[test]
    fn degrees_open_no_adjacency_file() {
        let dir = tempdir().unwrap();
        let t = AdjListType::OrderedBySource;
        let (ei, want) = dump_fans(dir.path(), 25);
        assert!(damage_all_but_offsets(dir.path()) > 0);
        let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
        assert_eq!(er.degrees(&t, 0..25).unwrap(), want);
        // inside one chunk, over a border, one vertex, none
        for r in [2..7, 8..21, 24..25, 10..20, 25..25] {
            let part = &want[r.start as usize..r.end as usize];
            assert_eq!(er.degrees(&t, r.clone()).unwrap(), part, "{r:?}");
        }
        assert!(er.neighbors(&t, 3).is_err(), "the files are damaged");
    }

    #[test]
    fn degrees_end_at_the_vertex_count_not_at_the_padding() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let t = AdjListType::OrderedBySource;
        let (ei, want) = dump_fans(base, 25);
        let path = base.join(ei.offset_chunk_path(&t, 2).unwrap());
        let mut off = concat_i64(
            &io::read_chunk(&path, &FileType::Parquet).unwrap(),
            OFFSET_COL,
        );
        assert_eq!(off.len(), 6);
        off.resize(11, *off.last().unwrap());
        write_offsets(&path, off);
        let er = EdgeReader::open(ei, base, &t).unwrap();
        assert_eq!(er.degrees(&t, 0..25).unwrap(), want);
        assert!(er.degrees(&t, 0..26).is_err(), "vertex 25 does not exist");
        assert!(er.degrees(&t, 30..31).is_err());
        let reversed = std::ops::Range { start: 5, end: 3 };
        assert!(er.degrees(&t, reversed).is_err());
    }

    #[test]
    fn degrees_without_an_offset_chunk_need_a_zero_edge_count() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let t = AdjListType::OrderedBySource;
        let (ei, mut want) = dump_fans(base, 25);
        std::fs::remove_file(base.join(ei.offset_chunk_path(&t, 1).unwrap())).unwrap();
        let count = base.join(ei.edge_count_path(&t, 1));
        assert!(io::read_count(&count).unwrap() > 0);
        let er = EdgeReader::open(ei, base, &t).unwrap();
        assert!(er.degrees(&t, 0..25).is_err(), "edges without offsets");
        assert_eq!(er.degrees(&t, 0..10).unwrap(), want[..10]);

        std::fs::write(&count, 0i64.to_le_bytes()).unwrap();
        want[10..20].fill(0);
        assert_eq!(er.degrees(&t, 0..25).unwrap(), want);

        std::fs::remove_file(&count).unwrap();
        assert!(er.degrees(&t, 0..25).is_err(), "no offsets and no count");
    }

    #[test]
    fn degrees_refuse_offsets_that_cannot_be_right() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let t = AdjListType::OrderedBySource;
        let (ei, _) = dump_fans(base, 10);
        let path = base.join(ei.offset_chunk_path(&t, 0).unwrap());
        let falling = vec![0, 2, 1, 3, 3, 3, 3, 3, 3, 3, 3];
        let short = vec![0, 1, 2];
        for off in [falling, short] {
            write_offsets(&path, off.clone());
            let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
            assert!(er.degrees(&t, 0..10).is_err(), "{off:?}");
        }
        let er = EdgeReader::open(ei, base, &t).unwrap();
        let u = AdjListType::UnorderedBySource;
        assert!(er.degrees(&u, 0..10).is_err(), "no offsets in this list");
        let d = AdjListType::OrderedByDest;
        assert!(er.degrees(&d, 0..0).is_err(), "not in the edge info");
    }

    /// The formats this build reads.
    fn formats() -> Vec<FileType> {
        let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
        if cfg!(feature = "orc") {
            all.push(FileType::Orc);
        }
        all
    }

    /// Ten vertices in one chunk, vertex `i` with the edges `0..i % 4` and the edge
    /// property `w`, every file in format `ft`.
    fn dump_fans_with_property(base: &Path, ft: &FileType) -> EdgeInfo {
        dump_fans_in_chunks(base, ft, 100)
    }

    /// The same 13 edges in edge chunks of `chunk_size`.
    fn dump_fans_in_chunks(base: &Path, ft: &FileType, chunk_size: u64) -> EdgeInfo {
        let ei = EdgeInfo::new("person", "knows", "person", chunk_size, 10, 10, false)
            .with_adj_list(AdjListInfo {
                ordered: true,
                aligned_by: "src".into(),
                file_type: ft.clone(),
                prefix: None,
            })
            .with_property_group(PropertyGroup::new(
                vec![Property::new("w", DataType::Int64)],
                ft.clone(),
            ));
        let mut eb = EdgesBuilder::new(ei.clone(), base, AdjListType::OrderedBySource, 10);
        for v in 0..10i64 {
            for d in 0..v % 4 {
                eb.add_edge(Edge::new(v, d).add_property("w", PropertyValue::Int64(v * 10 + d)));
            }
        }
        eb.dump().unwrap();
        ei
    }

    /// Write the chunk at `path` again without its last row.
    fn cut_last_row(path: &Path, ft: &FileType) {
        let all = io::read_chunk(path, ft).unwrap();
        let schema = all[0].schema();
        let one = arrow::compute::concat_batches(&schema, &all).unwrap();
        io::write_chunk(path, &[one.slice(0, one.num_rows() - 1)], ft).unwrap();
    }

    #[test]
    fn neighbors_of_a_damaged_chunk_are_an_error() {
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            let dir = tempdir().unwrap();
            let ei = dump_fans_with_property(dir.path(), &ft);
            let er = EdgeReader::open(ei.clone(), dir.path(), &t).unwrap();
            assert_eq!(er.neighbors(&t, 7).unwrap(), [0, 1, 2], "{ft:?}");
            let path = dir.path().join(ei.adj_list_chunk_path(&t, 0, 0).unwrap());
            std::fs::write(&path, b"damaged").unwrap();
            let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
            assert!(er.neighbors(&t, 7).is_err(), "{ft:?}");
        }
    }

    #[test]
    fn rows_a_chunk_no_longer_has_are_an_error() {
        // vertex 9 has the last edge: one row fewer and its list is not whole
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            let dir = tempdir().unwrap();
            let ei = dump_fans_with_property(dir.path(), &ft);
            let group = ei.property_groups[0].clone();
            cut_last_row(
                &dir.path().join(ei.adj_list_chunk_path(&t, 0, 0).unwrap()),
                &ft,
            );
            cut_last_row(
                &dir.path().join(ei.property_chunk_path(&t, &group, 0, 0)),
                &ft,
            );
            let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
            assert_eq!(er.neighbors(&t, 7).unwrap(), [0, 1, 2], "{ft:?}");
            assert!(er.neighbors(&t, 9).is_err(), "{ft:?}");
            let (vc, begin, end) = er.edge_range(&t, 7).unwrap();
            let w = er.read_property_rows(&t, &group, vc, begin, end, None);
            assert_eq!(concat_i64(&w.unwrap(), "w"), [70, 71, 72], "{ft:?}");
            let (vc, begin, end) = er.edge_range(&t, 9).unwrap();
            let w = er.read_property_rows(&t, &group, vc, begin, end, None);
            assert!(w.is_err(), "{ft:?}");
        }
    }

    #[test]
    fn a_neighbor_without_a_number_is_an_error() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let ei = dump_fans_with_property(dir.path(), &FileType::Csv);
        let path = dir.path().join(ei.adj_list_chunk_path(&t, 0, 0).unwrap());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\n9,0\n"), "{text}");
        std::fs::write(&path, text.replace("\n9,0\n", "\n9,\n")).unwrap();
        let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
        assert_eq!(er.neighbors(&t, 7).unwrap(), [0, 1, 2]);
        assert!(er.neighbors(&t, 9).is_err(), "not vertex 0");
    }

    #[test]
    fn neighbors_end_at_the_vertex_count_and_need_rising_offsets() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let (ei, _) = dump_fans(dir.path(), 5);
        let path = dir.path().join(ei.offset_chunk_path(&t, 0).unwrap());
        // 5 vertices in a chunk of 10, padded as the C++ writer does: 0 1 2 3 0 edges
        write_offsets(&path, vec![0, 0, 1, 3, 6, 6, 6, 6, 6, 6, 6]);
        let er = EdgeReader::open(ei.clone(), dir.path(), &t).unwrap();
        assert_eq!(er.neighbors(&t, 3).unwrap(), [0, 1, 2]);
        assert!(er.neighbors(&t, 4).unwrap().is_empty());
        assert!(er.neighbors(&t, 5).is_err(), "vertex 5 does not exist");

        write_offsets(&path, vec![0, 0, 3, 1, 6, 6]);
        let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
        assert!(er.neighbors(&t, 2).is_err(), "from row 3 to row 1");
    }

    fn rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// The rows each whole read of the edge type finds, `None` for an error: the list, all
    /// lists, the lists one by one, the CSR, the property group.
    fn whole_edge_reads(ei: &EdgeInfo, base: &Path) -> [Option<usize>; 5] {
        let t = AdjListType::OrderedBySource;
        let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
        let all = er.read_all_adj_lists(&t).ok();
        let each: Option<Vec<_>> = er.iter_vertex_chunks(&t).map(|r| r.ok()).collect();
        let lists = |l: Vec<(u64, Vec<RecordBatch>)>| l.iter().map(|(_, b)| rows(b)).sum();
        [
            er.read_adj_list(&t, 0).ok().map(|b| rows(&b)),
            all.map(lists),
            each.map(lists),
            er.read_csr(&t).ok().map(|(_, indices)| indices.len()),
            er.read_property_group(&t, &ei.property_groups[0], 0)
                .ok()
                .map(|b| rows(&b)),
        ]
    }

    type Damage = (&'static str, fn(&Path, &FileType));

    /// What can happen to a chunk file.
    const DAMAGES: [Damage; 3] = [
        ("damaged", |path, _| {
            std::fs::write(path, b"damaged").unwrap()
        }),
        ("one row short", cut_last_row),
        ("missing", |path, _| std::fs::remove_file(path).unwrap()),
    ];

    #[test]
    fn whole_edge_reads_give_every_row_or_an_error() {
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            for (what, damage) in DAMAGES {
                // 13 edges: chunks 0, 1 and 2 are full, chunk 3 has one row
                for chunk in [0, 1, 3] {
                    let dir = tempdir().unwrap();
                    let base = dir.path();
                    let ei = dump_fans_in_chunks(base, &ft, 4);
                    assert_eq!(whole_edge_reads(&ei, base), [Some(13); 5], "{ft:?}");

                    let group = &ei.property_groups[0];
                    let path = base.join(ei.property_chunk_path(&t, group, 0, chunk));
                    damage(&path, &ft);
                    let want = [Some(13), Some(13), Some(13), Some(13), None];
                    let got = whole_edge_reads(&ei, base);
                    assert_eq!(got, want, "{ft:?}: property chunk {chunk} {what}");

                    let path = base.join(ei.adj_list_chunk_path(&t, 0, chunk).unwrap());
                    damage(&path, &ft);
                    let got = whole_edge_reads(&ei, base);
                    assert_eq!(got, [None; 5], "{ft:?}: adjacency chunk {chunk} {what}");
                }
            }
        }
    }

    #[test]
    fn whole_vertex_reads_give_every_row_or_an_error() {
        for ft in formats() {
            for (what, damage) in DAMAGES {
                for chunk in [0, 2] {
                    let dir = tempdir().unwrap();
                    let base = dir.path();
                    let vi = VertexInfo::new("person", 4).with_property_group(PropertyGroup::new(
                        vec![Property::new("id", DataType::Int64).primary()],
                        ft.clone(),
                    ));
                    let mut vb = VerticesBuilder::new(vi.clone(), base);
                    for v in 0..10i64 {
                        vb.add_vertex(Vertex::new().add_property("id", PropertyValue::Int64(v)));
                    }
                    vb.dump().unwrap();
                    let reads = || {
                        let vr = VertexReader::open(vi.clone(), base).unwrap();
                        let group = &vi.property_groups[0];
                        let each: Option<Vec<_>> = crate::reader::VertexChunkIter::new(&vr, group)
                            .map(|r| r.ok())
                            .collect();
                        [
                            vr.read_property_group(group).ok().map(|b| rows(&b)),
                            each.map(|e| e.iter().map(|b| rows(b)).sum()),
                            vr.read_by_property("id").ok().map(|b| rows(&b)),
                            vr.read_property("id").ok().map(|b| rows(&b)),
                            vr.read_merged().ok().map(|b| b.num_rows()),
                        ]
                    };
                    assert_eq!(reads(), [Some(10); 5], "{ft:?}");
                    damage(
                        &base.join(vi.chunk_path(&vi.property_groups[0], chunk)),
                        &ft,
                    );
                    assert_eq!(reads(), [None; 5], "{ft:?}: chunk {chunk} {what}");
                }
            }
        }
    }

    #[test]
    fn a_short_offset_chunk_is_an_error() {
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            for (what, damage) in DAMAGES {
                let dir = tempdir().unwrap();
                let ei = dump_fans_in_chunks(dir.path(), &ft, 4);
                let er = EdgeReader::open(ei.clone(), dir.path(), &t).unwrap();
                assert_eq!(rows(&er.read_offset(&t, 0).unwrap()), 11, "{ft:?}");
                damage(&dir.path().join(ei.offset_chunk_path(&t, 0).unwrap()), &ft);
                assert!(er.read_offset(&t, 0).is_err(), "{ft:?}: {what}");
            }
        }
    }

    #[test]
    fn without_a_count_file_the_offsets_say_how_many_edges() {
        // SortAndWrite* of the C++ writer writes no count files
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let base = dir.path();
        let ei = dump_fans_in_chunks(base, &FileType::Csv, 4);
        let count = base.join(ei.edge_count_path(&t, 0));
        std::fs::remove_file(&count).unwrap();
        assert_eq!(whole_edge_reads(&ei, base), [Some(13); 5]);
        std::fs::remove_file(base.join(ei.adj_list_chunk_path(&t, 0, 3).unwrap())).unwrap();
        assert_eq!(
            whole_edge_reads(&ei, base),
            [None, None, None, None, Some(13)]
        );

        std::fs::write(&count, b"13").unwrap();
        assert_eq!(whole_edge_reads(&ei, base), [None; 5], "a damaged count");
    }

    #[test]
    fn without_count_and_offsets_only_the_last_chunk_may_be_short() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let base = dir.path();
        let ei = dump_fans_in_chunks(base, &FileType::Csv, 4);
        std::fs::remove_file(base.join(ei.edge_count_path(&t, 0))).unwrap();
        std::fs::remove_file(base.join(ei.offset_chunk_path(&t, 0).unwrap())).unwrap();
        let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
        assert_eq!(rows(&er.read_adj_list(&t, 0).unwrap()), 13);
        let last = base.join(ei.adj_list_chunk_path(&t, 0, 3).unwrap());
        std::fs::write(&last, b"damaged").unwrap();
        assert!(er.read_adj_list(&t, 0).is_err(), "no rows in the last one");
        std::fs::remove_file(&last).unwrap();
        cut_last_row(
            &base.join(ei.adj_list_chunk_path(&t, 0, 1).unwrap()),
            &FileType::Csv,
        );
        assert!(er.read_adj_list(&t, 0).is_err(), "chunk 1 of 3 is short");
    }

    #[test]
    fn more_edges_than_the_count_are_an_error() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let base = dir.path();
        let ei = dump_fans_in_chunks(base, &FileType::Parquet, 4);
        // 11: a row too many in chunk 2 and a chunk 3; 12: only the chunk 3
        for count in [11, 12] {
            io::write_count(base.join(ei.edge_count_path(&t, 0)), count).unwrap();
            assert_eq!(whole_edge_reads(&ei, base), [None; 5], "{count}");
        }
    }

    /// A count no memory holds, in a list whose edge chunks have no bound, is an error as any
    /// other wrong count is: nothing is made ready for that many edges.
    #[test]
    fn a_count_past_all_memory_is_an_error() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let base = dir.path();
        let mut ei = dump_fans_in_chunks(base, &FileType::Parquet, 100);
        ei.chunk_size = i64::MAX as u64;
        assert_eq!(whole_edge_reads(&ei, base), [Some(13); 5]);
        for count in [1 << 40, 1 << 59, i64::MAX as u64] {
            io::write_count(base.join(ei.edge_count_path(&t, 0)), count).unwrap();
            assert_eq!(whole_edge_reads(&ei, base), [None; 5], "{count}");
        }
    }

    /// Two edges in the first of two vertex chunks. The second one has a count of 0 and
    /// offsets of 0 and no other files, as the specification says; a reader must not mind
    /// when an older writer left chunk files without rows there.
    #[test]
    fn empty_chunk_files_are_read_where_there_are_no_edges() {
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            let dir = tempdir().unwrap();
            let base = dir.path();
            let ei = dump_fans_in_chunks(tempdir().unwrap().path(), &ft, 4);
            let group = &ei.property_groups[0];
            let mut eb = EdgesBuilder::new(ei.clone(), base, t.clone(), 20);
            for dst in 0..2i64 {
                eb.add_edge(Edge::new(3, dst).add_property("w", PropertyValue::Int64(dst)));
            }
            eb.dump().unwrap();
            let adj = |vc| base.join(ei.adj_list_chunk_path(&t, vc, 0).unwrap());
            let property = |vc| base.join(ei.property_chunk_path(&t, group, vc, 0));
            let count = io::read_count(base.join(ei.edge_count_path(&t, 1)));
            assert_eq!(count.unwrap(), 0, "{ft:?}");
            assert!(!adj(1).exists() && !property(1).exists(), "{ft:?}");
            let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
            let offsets = er.read_offset(&t, 1).unwrap();
            assert_eq!(concat_i64(&offsets, OFFSET_COL), [0; 11], "{ft:?}");

            for (from, to) in [(adj(0), adj(1)), (property(0), property(1))] {
                let batches = io::read_chunk(&from, &ft).unwrap();
                std::fs::create_dir_all(to.parent().unwrap()).unwrap();
                io::write_chunk(&to, &[batches[0].slice(0, 0)], &ft).unwrap();
                assert!(to.exists(), "{ft:?}");
            }
            assert_eq!(rows(&er.read_adj_list(&t, 1).unwrap()), 0, "{ft:?}");
            let got = er.read_property_group(&t, group, 1).unwrap();
            assert_eq!(rows(&got), 0, "{ft:?}");
            let all = er.read_all_adj_lists(&t).unwrap();
            assert_eq!(all.iter().map(|(_, b)| rows(b)).sum::<usize>(), 2, "{ft:?}");
            let (offsets, indices) = er.read_csr(&t).unwrap();
            assert_eq!((offsets.len(), &indices[..]), (21, &[0, 1][..]), "{ft:?}");

            // the same file with rows in it is still an error
            std::fs::copy(adj(0), adj(1)).unwrap();
            assert!(er.read_adj_list(&t, 1).is_err(), "{ft:?}");
        }
    }

    #[test]
    fn an_edge_chunk_size_of_zero_is_an_error() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let mut ei = dump_fans_in_chunks(dir.path(), &FileType::Parquet, 4);
        ei.chunk_size = 0;
        let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
        assert!(er.read_adj_list(&t, 0).is_err());
    }

    /// An info that is built in code can have a size of 0, which no info file can: every read of
    /// chunks is an error then, and none panics.
    #[test]
    fn a_vertex_chunk_size_of_zero_is_an_error_in_every_read() {
        let dir = tempdir().unwrap();
        let mut vi = person(10).with_labels(["a"]);
        let mut vb = VerticesBuilder::new(vi.clone(), dir.path());
        for i in 0..5 {
            let v = Vertex::new().add_property("id", PropertyValue::Int64(i));
            vb.add_vertex(v.add_label("a"));
        }
        vb.dump().unwrap();
        vi.chunk_size = 0;
        let people = VertexReader::open(vi.clone(), dir.path()).unwrap();
        assert!(people.chunk_count() > 0, "no chunk would be no error");
        let (group, late) = (&vi.property_groups[0], property("id").gt(2));
        let (all, some) = (
            people.vertices(),
            people.vertices().with_labels(&[]).unwrap(),
        );
        for (what, is_error) in [
            ("group", people.read_property_group(group).is_err()),
            (
                "a chunk",
                people.read_property_group_chunk(group, 0).is_err(),
            ),
            ("rows", people.read_group_rows(group, 0..5).is_err()),
            ("files", people.chunk_files(group).is_err()),
            ("a file", people.chunk_file_of(group, 3).is_err()),
            ("merged", people.read_merged().is_err()),
            ("a property", people.read_property("id").is_err()),
            ("stats", people.property_stats(&["id"]).is_err()),
            ("select", people.select(&["id"], None).is_err()),
            ("filter", people.select(&["id"], Some(&late)).is_err()),
            ("where", people.vertices_where(&late).is_err()),
            ("select one", people.select_chunk(0, &["id"], None).is_err()),
            (
                "each batch",
                people.for_each_batch(&["id"], None, |_, _| Ok(())).is_err(),
            ),
            ("labels", people.read_labels().is_err()),
            ("a label chunk", people.read_label_chunk(0).is_err()),
            ("labels of one", people.labels_of(3).is_err()),
            ("by label", people.vertices_with_label("a").is_err()),
            ("find", all.find(3).is_err()),
            ("a walk", all.iter().any(|v| v.is_err())),
            ("a walk over some", some.iter().any(|v| v.is_err())),
            (
                "chunk by chunk",
                VertexChunkIter::new(&people, group).any(|c| c.is_err()),
            ),
        ] {
            assert!(is_error, "{what}");
        }
    }

    #[test]
    fn a_size_of_zero_is_an_error_in_every_read_of_edges() {
        let t = AdjListType::OrderedBySource;
        let dir = tempdir().unwrap();
        let right = dump_fans_in_chunks(dir.path(), &FileType::Parquet, 4);
        let folder = Location::folder(dir.path());
        let store = Location::from(ChunkStore::new(Arc::new(InMemory::new()), "g"));
        for file in folder.files("").unwrap() {
            let bytes = folder.read(&file).unwrap();
            store.write(&file, bytes).unwrap();
        }
        let group = &right.property_groups[0];
        for (edges, vertices) in [(0, 10), (4, 0), (0, 0)] {
            let mut ei = right.clone();
            (ei.chunk_size, ei.src_chunk_size) = (edges, vertices);
            for place in [&folder, &store] {
                let list = EdgeReader::open(ei.clone(), place.clone(), &t).unwrap();
                assert!(
                    list.vertex_chunk_count(&t) > 0,
                    "no chunk would be no error"
                );
                for (what, is_error) in [
                    ("csr", list.read_csr(&t).is_err()),
                    ("all lists", list.read_all_adj_lists(&t).is_err()),
                    ("a list", list.read_adj_list(&t, 0).is_err()),
                    ("offsets", list.read_offset(&t, 0).is_err()),
                    ("group", list.read_property_group(&t, group, 0).is_err()),
                    ("select", list.select(&t, 0, &["w"], None).is_err()),
                    ("select all", list.select_all(&t, &["w"], None).is_err()),
                    (
                        "each batch",
                        list.for_each_batch(&t, &["w"], None, |_, _| Ok(()))
                            .is_err(),
                    ),
                    ("degrees", list.degrees(&t, 0..3).is_err()),
                    ("degree stats", list.degree_stats(&t).is_err()),
                    ("neighbors", list.neighbors(&t, 3).is_err()),
                    ("neighbors of", list.neighbors_of(&t, &[3, 2]).is_err()),
                    ("range", list.edge_range(&t, 3).is_err()),
                    ("rows", list.read_adj_list_rows(&t, 0, 0, 3, None).is_err()),
                    (
                        "property rows",
                        list.read_property_rows(&t, group, 0, 0, 3, None).is_err(),
                    ),
                    ("stats", list.property_stats(&t, &["w"]).is_err()),
                    ("count", list.edge_count(&t, 0).is_err()),
                    ("chunk count", list.edge_chunk_count(&t, 0).is_err()),
                    ("numbers", list.edge_chunk_numbers(&t).is_err()),
                    ("files", list.adj_list_files(&t, 0).is_err()),
                    ("a file", list.adj_list_file_of(&t, 3).is_err()),
                    ("offset file", list.offset_file(&t, 0).is_err()),
                    ("property files", list.property_files(&t, group, 0).is_err()),
                    ("a walk", list.edges(&t).is_err()),
                    (
                        "chunk by chunk",
                        list.iter_vertex_chunks(&t).any(|c| c.is_err()),
                    ),
                    (
                        "asked ahead",
                        list.ask_ahead(&t, &[group])
                            .and_then(|list| list.read_csr(&t))
                            .is_err(),
                    ),
                ] {
                    assert!(is_error, "{what}, {edges} edges and {vertices} vertices");
                }
            }
        }
    }

    #[test]
    fn empty_values_in_the_only_column_keep_their_rows() {
        let t = AdjListType::OrderedBySource;
        for ft in formats() {
            let dir = tempdir().unwrap();
            let group =
                PropertyGroup::new(vec![Property::new("note", DataType::String)], ft.clone());
            let ei = EdgeInfo::new("person", "knows", "person", 100, 10, 10, false)
                .with_adj_list(AdjListInfo {
                    ordered: true,
                    aligned_by: "src".into(),
                    file_type: ft.clone(),
                    prefix: None,
                })
                .with_property_group(group.clone());
            let mut eb = EdgesBuilder::new(ei.clone(), dir.path(), t.clone(), 10);
            for v in 0..6i64 {
                let e = Edge::new(v, 0);
                eb.add_edge(if v % 3 == 1 {
                    e.add_property("note", PropertyValue::String(format!("n{v}")))
                } else {
                    e
                });
            }
            eb.dump().unwrap();
            let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
            let got = er.read_property_group(&t, &group, 0);
            assert_eq!(got.map(|b| rows(&b)).ok(), Some(6), "{ft:?}");
        }
    }

    /// Every whole read of the upstream sample graphs gives what the count files say.
    #[test]
    fn upstream_samples_are_read_whole() {
        let Some(root) = testdata() else {
            return;
        };
        let (mut vertex_groups, mut lists) = (0, 0);
        for dir in [
            "ldbc_sample/parquet",
            "ldbc_sample/csv",
            "ldbc_sample/json",
            "ldbc_sample/orc",
            "modern_graph",
            "nebula",
            "neo4j",
        ] {
            let base = root.join(dir);
            for entry in std::fs::read_dir(&base).unwrap() {
                let path = entry.unwrap().path();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                if name.contains(".vertex.") {
                    let Ok(vi) = VertexInfo::load(&path) else {
                        continue;
                    };
                    let Ok(vr) = VertexReader::open(vi.clone(), &base) else {
                        continue;
                    };
                    for group in &vi.property_groups {
                        if !formats().contains(&group.file_type) {
                            continue;
                        }
                        let got = vr.read_property_group(group).unwrap();
                        assert_eq!(rows(&got) as u64, vr.vertex_count(), "{}", path.display());
                        vertex_groups += 1;
                    }
                } else if name.contains(".edge.") {
                    let Ok(ei) = EdgeInfo::load(&path) else {
                        continue;
                    };
                    for a in &ei.adj_lists {
                        let t = a.adj_list_type().unwrap();
                        let Ok(er) = EdgeReader::open(ei.clone(), &base, &t) else {
                            continue;
                        };
                        if !formats().contains(&a.file_type) {
                            continue;
                        }
                        for (vc, batches) in er.read_all_adj_lists(&t).unwrap() {
                            let count = io::read_count(base.join(ei.edge_count_path(&t, vc)));
                            let count = count.unwrap() as usize;
                            let what = format!("{} {t:?} {vc}", path.display());
                            assert_eq!(rows(&batches), count, "{what}");
                            for group in &ei.property_groups {
                                let got = er.read_property_group(&t, group, vc).unwrap();
                                assert_eq!(rows(&got), count, "{what}");
                            }
                        }
                        lists += 1;
                    }
                }
            }
        }
        eprintln!("{vertex_groups} vertex groups and {lists} lists read whole");
        assert!(
            vertex_groups >= 10 && lists >= 10,
            "{vertex_groups} {lists}"
        );
    }

    fn write_offsets(path: &Path, off: Vec<i64>) {
        let schema = Arc::new(Schema::new(vec![Field::new(
            OFFSET_COL,
            ArrowDataType::Int64,
            false,
        )]));
        let b = RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(off))]).unwrap();
        io::write_chunk(path, &[b], &FileType::Parquet).unwrap();
    }

    #[test]
    fn legacy_extension_chunks_are_still_read() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let vi = dump_people(base, 5, 10);
        let spec = base.join("vertex/person/id/chunk0");
        std::fs::rename(&spec, base.join("vertex/person/id/chunk0.parquet")).unwrap();
        let vr = VertexReader::open(vi, base).unwrap();
        let ids = concat_i64(&vr.read_by_property("id").unwrap(), "id");
        assert_eq!(ids, vec![1000, 1001, 1002, 1003, 1004]);
    }

    #[test]
    fn dumped_layout_validates_strictly() {
        let dir = tempdir().unwrap();
        let base = dir.path();
        let vi = dump_people(base, 25, 10);
        let ei = knows(10, 4, true);
        let mut eb = EdgesBuilder::new(ei.clone(), base, AdjListType::OrderedBySource, 25);
        for i in 0..24i64 {
            eb.add_edge(Edge::new(i, i + 1));
        }
        eb.dump().unwrap();
        let opts = ValidateOptions::default();
        let mut issues = validate_vertex_info(&vi, base, &opts);
        issues.extend(validate_edge_info(&ei, base, &opts));
        let errs: Vec<_> = issues
            .iter()
            .filter(|i| i.severity == Severity::Error)
            .map(|i| i.to_string())
            .collect();
        assert!(errs.is_empty(), "{errs:?}");
    }

    #[test]
    fn table_writers_match_row_builders() {
        // The table writers take Arrow columns directly; their output must be
        // the same files the row builders write.
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let vi = dump_people(a.path(), 25, 10);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", ArrowDataType::Int64, false),
            Field::new("name", ArrowDataType::Utf8, true),
        ]));
        let table = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(
                    (0..25).map(|i| 1000 + i).collect::<Vec<i64>>(),
                )),
                Arc::new(StringArray::from(
                    (0..25).map(|i| format!("p{i}")).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        assert_eq!(write_vertex_table(&vi, b.path(), &table).unwrap(), 25);

        let ei = knows(10, 4, true);
        let t = AdjListType::OrderedBySource;
        let mut eb = EdgesBuilder::new(ei.clone(), a.path(), t.clone(), 25);
        let (mut s, mut d) = (Vec::new(), Vec::new());
        // Deliberately unsorted input.
        for i in (0..24i64).rev() {
            eb.add_edge(Edge::new(i, (i * 7) % 25));
            s.push(i);
            d.push((i * 7) % 25);
        }
        eb.dump().unwrap();
        let eschema = Arc::new(Schema::new(vec![
            Field::new(SRC_INDEX_COL, ArrowDataType::Int64, false),
            Field::new(DST_INDEX_COL, ArrowDataType::Int64, false),
        ]));
        let edges = RecordBatch::try_new(
            eschema,
            vec![Arc::new(Int64Array::from(s)), Arc::new(Int64Array::from(d))],
        )
        .unwrap();
        assert_eq!(write_edge_table(&ei, b.path(), &t, &edges, 25).unwrap(), 24);

        for rel in [
            "vertex/person/vertex_count",
            "vertex/person/id/chunk0",
            "vertex/person/name/chunk2",
            "edge/person_knows_person/ordered_by_source/edge_count2",
            "edge/person_knows_person/ordered_by_source/offset/chunk1",
            "edge/person_knows_person/ordered_by_source/adj_list/part1/chunk0",
        ] {
            let ft = FileType::Parquet;
            if rel.contains("count") {
                assert_eq!(
                    std::fs::read(a.path().join(rel)).unwrap(),
                    std::fs::read(b.path().join(rel)).unwrap(),
                    "{rel}"
                );
            } else {
                let x = io::read_chunk(a.path().join(rel), &ft).unwrap();
                let y = io::read_chunk(b.path().join(rel), &ft).unwrap();
                assert_eq!(x, y, "{rel}");
            }
        }
    }

    // ---- upstream `testing` data ----

    fn testdata() -> Option<std::path::PathBuf> {
        crate::tests::upstream_testing_dir()
    }

    /// Read ldbc_sample in one format: vertex count from the count file, the
    /// merged vertex table, and the ordered_by_source CSR, checked against the
    /// ordered_by_dest CSR of the same edges.
    fn check_ldbc_sample(fmt: &str) {
        let Some(root) = testdata() else {
            eprintln!("upstream testing data not found; skipping");
            return;
        };
        let base = root.join("ldbc_sample").join(fmt);
        let vi = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
        let ei = EdgeInfo::load(base.join("person_knows_person.edge.yml")).unwrap();

        let vr = VertexReader::open(vi, &base).unwrap();
        assert_eq!(vr.vertex_count(), 903);
        let merged = vr.read_merged().unwrap();
        assert_eq!(merged.num_rows(), 903);
        assert!(merged.column_by_name("firstName").is_some());

        let t = AdjListType::OrderedBySource;
        let er = EdgeReader::open(ei.clone(), &base, &t).unwrap();
        let (offsets, indices) = er.read_csr(&t).unwrap();
        assert_eq!(offsets.len(), 904);
        assert_eq!(indices.len(), 6626);
        assert_eq!(*offsets.last().unwrap() as usize, indices.len());

        // Same edge multiset as the ordered_by_dest list (CSC of the same graph).
        let d = AdjListType::OrderedByDest;
        let dr = EdgeReader::open(ei, &base, &d).unwrap();
        let (doff, didx) = dr.read_csr(&d).unwrap();
        let mut pairs = Vec::new();
        for v in 0..doff.len() - 1 {
            for &s in &didx[doff[v] as usize..doff[v + 1] as usize] {
                pairs.push((s, v as i64));
            }
        }
        pairs.sort_unstable();
        let mut csr_pairs = Vec::new();
        for v in 0..903usize {
            for &d in &indices[offsets[v] as usize..offsets[v + 1] as usize] {
                csr_pairs.push((v as i64, d));
            }
        }
        csr_pairs.sort_unstable();
        assert_eq!(pairs, csr_pairs);
    }

    #[test]
    fn upstream_ldbc_sample_parquet() {
        check_ldbc_sample("parquet");
    }

    #[test]
    fn upstream_ldbc_sample_csv() {
        check_ldbc_sample("csv");
    }

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    /// The test of https://github.com/apache/incubator-graphar/issues/1065: the degrees of
    /// ldbc_sample with every adjacency and property file damaged.
    #[test]
    fn upstream_degrees_with_damaged_adjacency_files() {
        let Some(root) = testdata() else {
            return;
        };
        let mut formats = vec!["parquet", "csv"];
        if cfg!(feature = "orc") {
            formats.push("orc");
        }
        for fmt in formats {
            let dir = tempdir().unwrap();
            let base = dir.path();
            copy_dir(&root.join("ldbc_sample").join(fmt), base);
            let ei = EdgeInfo::load(base.join("person_knows_person.edge.yml")).unwrap();
            for t in [AdjListType::OrderedBySource, AdjListType::OrderedByDest] {
                let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
                let (offsets, _) = er.read_csr(&t).unwrap();
                let want: Vec<u64> = offsets.windows(2).map(|w| (w[1] - w[0]) as u64).collect();
                assert_eq!(want.len(), 903);
                let v = want.iter().position(|&d| d > 0).unwrap() as u64;
                assert_eq!(er.neighbors(&t, v).unwrap().len() as u64, want[v as usize]);

                let list = base.join(ei.vertex_count_path(&t));
                assert!(damage_all_but_offsets(list.parent().unwrap()) > 0);
                let er = EdgeReader::open(ei.clone(), base, &t).unwrap();
                let got = er.degrees(&t, 0..903).unwrap();
                assert_eq!(got, want, "{fmt} {t:?}");
                assert_eq!(got.iter().sum::<u64>(), 6626);
                assert!(
                    er.neighbors(&t, v).is_err(),
                    "{fmt} {t:?}: the files are damaged"
                );
            }
        }
    }

    #[test]
    fn upstream_int32_offsets_are_read() {
        // The Spark-written neo4j sample stores `_graphArOffset` as int32.
        let Some(root) = testdata() else {
            return;
        };
        let base = root.join("neo4j");
        let ei = EdgeInfo::load(base.join("Person_ACTED_IN_Movie.edge.yml")).unwrap();
        for t in [AdjListType::OrderedBySource, AdjListType::OrderedByDest] {
            let er = EdgeReader::open(ei.clone(), &base, &t).unwrap();
            let (offsets, indices) = er.read_csr(&t).unwrap();
            assert_eq!(*offsets.last().unwrap() as usize, indices.len());
            assert!(!indices.is_empty());
            let n = offsets.len() as u64 - 1;
            let degrees = er.degrees(&t, 0..n).unwrap();
            assert_eq!(degrees.iter().sum::<u64>() as usize, indices.len());
        }
    }

    #[test]
    fn upstream_csv_properties_keep_declared_types() {
        // CSV carries no types; a string property that looks like a
        // timestamp must come back as the declared `string`.
        let Some(root) = testdata() else {
            return;
        };
        let base = root.join("ldbc_sample/csv");
        let ei = EdgeInfo::load(base.join("person_knows_person.edge.yml")).unwrap();
        let t = AdjListType::OrderedBySource;
        let er = EdgeReader::open(ei.clone(), &base, &t).unwrap();
        let group = ei.property_groups[0].clone();
        let batches = er.read_property_group(&t, &group, 0).unwrap();
        let field = batches[0]
            .schema()
            .field_with_name("creationDate")
            .unwrap()
            .clone();
        assert_eq!(field.data_type(), &ArrowDataType::Utf8);

        let vi = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
        let merged = VertexReader::open(vi, &base)
            .unwrap()
            .read_merged()
            .unwrap();
        assert_eq!(
            merged.schema().field_with_name("id").unwrap().data_type(),
            &ArrowDataType::Int64
        );
    }

    #[cfg(feature = "orc")]
    #[test]
    fn upstream_ldbc_sample_orc() {
        check_ldbc_sample("orc");
    }

    /// The ORC files of ldbc_sample (written by the GraphAr C++ library) read
    /// to the same values as its Parquet files: every vertex column, the
    /// edge property group of each chunk, and both adjacency lists.
    /// Same column names, types and values. Nullability is not compared: the
    /// ORC reader marks the fields of these files not nullable, the Parquet
    /// reader nullable.
    #[cfg(feature = "orc")]
    fn same_values(o: &RecordBatch, p: &RecordBatch, what: &str) {
        let names_types = |b: &RecordBatch| -> Vec<(String, ArrowDataType)> {
            b.schema()
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect()
        };
        assert_eq!(names_types(o), names_types(p), "{what}");
        assert_eq!(o.columns(), p.columns(), "{what}");
    }

    #[cfg(feature = "orc")]
    #[test]
    fn upstream_ldbc_sample_orc_reads_as_parquet() {
        let Some(root) = testdata() else {
            eprintln!("upstream testing data not found; skipping");
            return;
        };
        let open = |fmt: &str| {
            let base = root.join("ldbc_sample").join(fmt);
            let vi = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
            let ei = EdgeInfo::load(base.join("person_knows_person.edge.yml")).unwrap();
            (base, vi, ei)
        };
        let (pbase, pvi, pei) = open("parquet");
        let (obase, ovi, oei) = open("orc");

        let pv = VertexReader::open(pvi, &pbase)
            .unwrap()
            .read_merged()
            .unwrap();
        let ov = VertexReader::open(ovi, &obase)
            .unwrap()
            .read_merged()
            .unwrap();
        assert_eq!(ov.num_rows(), 903);
        same_values(&ov, &pv, "vertices");

        for t in [AdjListType::OrderedBySource, AdjListType::OrderedByDest] {
            let pr = EdgeReader::open(pei.clone(), &pbase, &t).unwrap();
            let or = EdgeReader::open(oei.clone(), &obase, &t).unwrap();
            assert_eq!(or.read_csr(&t).unwrap(), pr.read_csr(&t).unwrap());
            let pg = pei.property_groups[0].clone();
            let og = oei.property_groups[0].clone();
            for chunk in 0..10 {
                let p = pr.read_property_group(&t, &pg, chunk).unwrap();
                let o = or.read_property_group(&t, &og, chunk).unwrap();
                let p = arrow::compute::concat_batches(&p[0].schema(), &p).unwrap();
                let o = arrow::compute::concat_batches(&o[0].schema(), &o).unwrap();
                same_values(&o, &p, &format!("{t:?} chunk {chunk}"));
            }
        }
    }

    #[test]
    fn upstream_ldbc_sample_validates_strictly() {
        let Some(root) = testdata() else {
            return;
        };
        for fmt in ["parquet", "csv", "orc"] {
            let issues = crate::validate::validate_graph_dir(
                root.join("ldbc_sample")
                    .join(fmt)
                    .join("ldbc_sample.graph.yml"),
            );
            let errs: Vec<_> = issues
                .iter()
                .filter(|i| i.severity == Severity::Error)
                .map(|i| i.to_string())
                .collect();
            assert!(errs.is_empty(), "{fmt}: {errs:?}");
        }
    }

    #[test]
    fn upstream_offsets_column_is_named() {
        let Some(root) = testdata() else {
            return;
        };
        let p = root
            .join("ldbc_sample/parquet/edge/person_knows_person/ordered_by_source/offset/chunk0");
        let b = io::read_chunk(p, &FileType::Parquet).unwrap();
        assert_eq!(b[0].schema().field(0).name(), OFFSET_COL);
        assert_eq!(b[0].column(0).len(), 101);
    }
}
