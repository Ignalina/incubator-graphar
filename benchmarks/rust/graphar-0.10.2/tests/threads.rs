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

//! The threads of this process: none for one thread or little work, a few that end for the first
//! small reads, and then those of the location, which are started once. The only test of its file, as
//! others would start threads too.
#![cfg(all(target_os = "linux", feature = "spec"))]

use std::{collections::BTreeSet, time::Duration};

use graphar::{
    AdjListInfo, AdjListType, Edge, EdgeInfo, EdgeReader, EdgesBuilder, FileType, Location,
};

/// The threads there are.
fn threads() -> BTreeSet<String> {
    let all = std::fs::read_dir("/proc/self/task").unwrap();
    all.map(|t| t.unwrap().file_name().into_string().unwrap())
        .collect()
}

/// The threads when there are `count`: one that has ended is there for a moment longer.
#[track_caller]
fn settled(count: usize) -> BTreeSet<String> {
    for _ in 0..10_000 {
        let now = threads();
        if now.len() == count {
            return now;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("{} threads, not {count}", threads().len());
}

#[test]
fn threads_are_started_once() {
    let dir = tempfile::tempdir().unwrap();
    let list = AdjListType::OrderedBySource;
    let info = EdgeInfo::new("a", "e", "a", 4, 10, 10, true)
        .with_adj_list(AdjListInfo::new(&list, FileType::Parquet));
    let before = threads();

    // one thread: none is started
    let mut writer = EdgesBuilder::new(info.clone(), dir.path(), list.clone(), 100).with_threads(1);
    (0..100).for_each(|v| writer.add_edge(Edge::new(v, 99 - v)));
    writer.dump().unwrap();
    let place = Location::folder(dir.path());
    let open = || EdgeReader::open(info.clone(), place.clone(), &list).unwrap();
    let csr = open().with_threads(1).read_csr(&list).unwrap();
    // little work: a vertex chunk
    for _ in 0..100 {
        assert_eq!(open().read_adj_list(&list, 0).unwrap().len(), 3);
        assert_eq!(open().degrees(&list, 0..10).unwrap(), vec![1; 10]);
    }
    assert_eq!(threads(), before);

    // a read of a location that has no other is not worth threads that stay
    let once = EdgeReader::open(info.clone(), Location::folder(dir.path()), &list).unwrap();
    assert_eq!(once.read_csr(&list).unwrap(), csr);
    settled(before.len());

    // reads that have started as many threads as the location gets, and the next ones have these:
    // one for each core, and four that read and write large tables for them
    let cores = std::thread::available_parallelism().unwrap().get();
    let expected = if cores == 1 { 0 } else { cores + 4 };
    for _ in 0..cores + 4 {
        assert_eq!(open().read_csr(&list).unwrap(), csr);
    }
    let started = settled(before.len() + expected);
    for _ in 0..10 {
        let reader = open();
        assert_eq!(reader.read_csr(&list).unwrap(), csr);
        assert_eq!(reader.read_all_adj_lists(&list).unwrap().len(), 10);
        assert_eq!(reader.degrees(&list, 0..100).unwrap(), vec![1; 100]);
    }
    assert_eq!(threads(), started);
}
