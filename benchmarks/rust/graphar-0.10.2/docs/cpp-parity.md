# GraphAr C++ and the Rust crate: API parity

This page puts every public API of GraphAr C++ (`cpp/src/graphar/` of apache/incubator-graphar, main of
2026-12-19) next to this crate. For each class and public function it says what it does for a user and
which Rust item does the same. It looks at behaviour too, not only at names.

| state | meaning | rows |
|---|---|---|
| OK | Rust does the same; the Rust column names the item | 259 |
| DIFFERS | Rust does it in another way on purpose, or leaves out an old file form; the Rust column says how | 9 |
| NOT NEEDED | C++ needs it, Rust does not (Arrow plumbing done another way, `Status` and macros, build helpers); the Rust column says why | 53 |

Rust paths are from the crate root. Features: `spec` (default), `info`, `orc`, `hdfs`, `encryption`, `engine`.

What this crate has and C++ has not: JSON chunks, formats of the user, lists as edge properties, CSV
read with the settings it was written with, the labels of one vertex, degrees of a range of vertices,
a whole list as CSR, and errors where C++ writes a broken graph.

## `graph_info.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Property` (fields `name`, `type`, `is_primary`, `is_nullable`, `cardinality`) | one property | `metadata::Property` (`name`, `data_type`, `is_primary`, `is_nullable`, `cardinality`); `Property::new`, `Property::primary`, `Property::with_cardinality` | OK |
| `Property` ctor: primary key is never nullable | `is_nullable = !is_primary && is_nullable` | `metadata::Property`: a primary property is never nullable, also when the file says so | OK |
| `operator==(Property, Property)` | compare properties | `Property: PartialEq` | OK |
| `PropertyGroup` ctor | group with properties, file type, prefix; empty prefix becomes `a_b/` | `metadata::PropertyGroup::new` + public field `prefix: Option<String>`; `PropertyGroup::dir_name` derives `a_b` when `None` | OK |
| `PropertyGroup::GetProperties`, `GetFileType`, `GetPrefix`, `HasProperty` | group getters | `PropertyGroup` fields `properties`, `file_type`, `prefix` / `PropertyGroup::dir_name`; `PropertyGroup::has_property` | OK |
| `PropertyGroup::IsValidated` | not empty, unique non-empty names, type set, file type CSV/Parquet/ORC, no list type or non-single cardinality in CSV | `check_vertex_info`, `check_edge_info`; JSON is allowed here | OK |
| `operator<<(PropertyGroup)` | print names joined by `_` | NOT NEEDED: `Debug` derive; `PropertyGroup::dir_name` gives the joined names | NOT NEEDED |
| `operator==(PropertyGroup, PropertyGroup)` | compare groups | `PropertyGroup: PartialEq` (a prefix left out is the one it stands for) | OK |
| `AdjacentList` ctor | adj list with type, file type, prefix (default `<type>/`) | `AdjListInfo::new(&adj_type, file_type)`, field `prefix` | OK |
| `AdjacentList::GetType` | adj list type | `metadata::AdjListInfo::adj_list_type` (returns `Result`) | OK |
| `AdjacentList::GetFileType` | file type | `AdjListInfo` field `file_type` | OK |
| `AdjacentList::GetPrefix` | path prefix used for its files | `AdjListInfo::prefix`, `EdgeInfo::adj_list_dir`, used by every path, reader, writer and the validator | OK |
| `AdjacentList::IsValidated` | known type, prefix set, file type CSV/Parquet/ORC | `check_edge_info`; JSON is allowed here | OK |
| `VertexInfo` ctor | build a vertex info | `VertexInfo::new` (default prefix `vertex/<type>/`, as the sample graphs have; a file without one gets `<type>/`, as in C++), `with_labels`, fields | OK |
| `VertexInfo::AddPropertyGroup` | new info with one more group; error if a property name already exists | `with_property_group`; a name that stands twice is found by `check_vertex_info`, and `Graph::save` refuses it | OK |
| `VertexInfo::RemovePropertyGroup` | new info without a group | `without_property_group`; `EdgeInfo::without_adj_list` | OK |
| `VertexInfo` getters: `GetType`, `GetChunkSize`, `GetPrefix`, `GetLabels`, `PropertyGroupNum`, `GetPropertyGroups` | getters | fields `vertex_type`, `chunk_size`, `prefix`, `labels`, `property_groups` (`.len()`) | OK |
| `VertexInfo::version` | parsed `InfoVersion` | field `version` (text), `InfoVersion::parse` | OK |
| `VertexInfo::GetPropertyGroup` | group that holds a property | `metadata::VertexInfo::find_property_group` | OK |
| `VertexInfo::GetPropertyGroupByIndex` | group at index | `property_groups.get(i)` | OK |
| `VertexInfo::HasProperty`, `GetPropertyType`, `GetPropertyCardinality`, `IsPrimaryKey`, `IsNullableKey` | lookups by property name | `property(name)` gives the `Property`: type, cardinality, primary, nullable | OK |
| `VertexInfo::HasPropertyGroup` | is this group part of the info | `has_property_group` | OK |
| `VertexInfo::GetFilePath` | `<prefix><group prefix>chunk<N>` | `metadata::VertexInfo::chunk_path` (returns `PathBuf`, no error case) | OK |
| `VertexInfo::GetPathPrefix` | directory of a group's chunks | `VertexInfo::group_path` | OK |
| `VertexInfo::GetVerticesNumFilePath` | `<prefix>vertex_count` | `metadata::VertexInfo::vertex_count_path` | OK |
| `VertexInfo::IsValidated` | type not empty, chunk_size > 0, prefix set, groups valid, names unique | `check_vertex_info`, `check_edge_info`: every fault with its text. An edge property with many values is a warning: C++ refuses it | OK |
| `VertexInfo::Load(std::shared_ptr<Yaml>)` | info from parsed YAML | NOT NEEDED: Rust has no YAML tree type; serde does it | NOT NEEDED |
| `VertexInfo::Load(const std::string&)` | info from a YAML string | `from_yaml`; `Location::read_info` from a folder or a store | OK |
| `VertexInfo::Dump` | YAML string; error if not validated | `to_yaml`, `save`, `Location::write_info` (S3, HDFS). `Graph::save` refuses what the checks find | OK |
| `VertexInfo::Save` | write YAML to a path or URI (S3, HDFS); error if not validated | `to_yaml`, `save`, `Location::write_info` (S3, HDFS). `Graph::save` refuses what the checks find | OK |
| Load: missing vertex `prefix` | C++ derives `<type>/`, e.g. `person/` | the same | OK |
| Load: missing `chunk_size` | C++ reads 0: loads, then `IsValidated` is false | an error at load, `MissingField`; a 0 is an error at load too. C++ loads both and finds the fault later | DIFFERS |
| Load: missing `version` | C++ keeps no version, `Dump` writes none | a missing version is read as `gar/v1` | DIFFERS |
| Load: missing `type` (or empty) | C++ loads `""`, `IsValidated` false | an error at load, `MissingField` | DIFFERS |
| Load: missing `file_type` | error | error (missing field) | OK |
| Load: unknown `file_type` | error at load (`StringToFileType` throws) | a name that is not of the format is `FileType::Extension`, for formats of the user (`register_format`); one that is not registered is found by the checks, and an error when it is used | DIFFERS |
| Load: unknown `data_type` | error at load | error at load ("unknown data type") | OK |
| Load: duplicate property names | loads; `IsValidated` false, so `Dump`/`Save` fail | loads; `check_vertex_info` finds it, `Graph::save` refuses it | OK |
| `EdgeInfo` ctor | build an edge info | `EdgeInfo::new` (default prefix `edge/<s>_<e>_<d>/`, see `VertexInfo`), `with_adj_list`, `with_property_group` | OK |
| `EdgeInfo::AddAdjacentList` | new info with one more adj list; error if type exists | `with_adj_list`, `with_property_group`; doubles are found by `check_edge_info` | OK |
| `EdgeInfo::AddPropertyGroup` | new info with one more group; error on duplicate name | `with_adj_list`, `with_property_group`; doubles are found by `check_edge_info` | OK |
| `EdgeInfo::RemoveAdjacentList`, `RemovePropertyGroup` | new info without it | `without_property_group`; `EdgeInfo::without_adj_list` | OK |
| `EdgeInfo` getters: `GetSrcType`, `GetEdgeType`, `GetDstType`, `GetChunkSize`, `GetSrcChunkSize`, `GetDstChunkSize`, `GetPrefix`, `IsDirected`, `PropertyGroupNum`, `GetPropertyGroups` | getters | fields `src_type`, `edge_type`, `dst_type`, `chunk_size`, `src_chunk_size`, `dst_chunk_size`, `prefix`, `directed`, `property_groups` | OK |
| `EdgeInfo::version` | parsed `InfoVersion` | field `version` (text), `InfoVersion::parse` | OK |
| `EdgeInfo::HasAdjacentListType`, `GetAdjacentList` | adj list of a type | `metadata::EdgeInfo::get_adj_list_info` (`Option`) | OK |
| `EdgeInfo::GetPropertyGroup`, `GetPropertyGroupByIndex` | find a group | `metadata::EdgeInfo::find_property_group`; `property_groups.get(i)` | OK |
| `EdgeInfo::HasProperty`, `GetPropertyType`, `IsPrimaryKey`, `IsNullableKey` | lookups by name | `property(name)` gives the `Property`: type, cardinality, primary, nullable | OK |
| `EdgeInfo::HasPropertyGroup` | is this group part of the info | `has_property_group` | OK |
| `EdgeInfo::GetVerticesNumFilePath` | `<prefix><adj prefix>vertex_count` | `EdgeInfo::vertex_count_path` | OK |
| `EdgeInfo::GetEdgesNumFilePath` | `<prefix><adj prefix>edge_count<N>` | `EdgeInfo::edge_count_path` | OK |
| `EdgeInfo::GetAdjListFilePath` | `.../adj_list/part<N>/chunk<M>` | `EdgeInfo::adj_list_chunk_path` | OK |
| `EdgeInfo::GetAdjListOffsetFilePath` | `.../offset/chunk<N>` | `EdgeInfo::offset_chunk_path` | OK |
| `EdgeInfo::GetPropertyFilePath` | `.../<group prefix>part<N>/chunk<M>` | `EdgeInfo::property_chunk_path` | OK |
| `EdgeInfo::GetAdjListPathPrefix`, `GetOffsetPathPrefix`, `GetPropertyGroupPathPrefix` | directories of the chunks | `EdgeInfo::adj_list_path`, `offset_path`, `group_path` | OK |
| `EdgeInfo::IsValidated` | names, sizes > 0, at least one adj list, no duplicate adj type, groups valid, single cardinality | `check_vertex_info`, `check_edge_info`: every fault with its text. An edge property with many values is a warning: C++ refuses it | OK |
| `EdgeInfo::Load(yaml)` / `Load(string)` | info from YAML | `from_yaml`; `Location::read_info` from a folder or a store | OK |
| Load: missing edge `prefix` | C++ derives `<src>_<edge>_<dst>/` | the same | OK |
| Load: missing `src_chunk_size` / `dst_chunk_size` | C++ reads 0 (invalid) | an error at load, `MissingField`; a 0 is an error at load too. C++ loads both and finds the fault later | DIFFERS |
| Load: edge property with `cardinality` list/set | error `YamlError` | an error at load | OK |
| `EdgeInfo::Dump` / `Save` | YAML string / file or URI; refuse if not validated | `to_yaml`, `save`, `Location::write_info` (S3, HDFS). `Graph::save` refuses what the checks find | OK |
| `GraphInfo` ctor | graph from name, vertex infos, edge infos, labels, prefix, version, extra info | `Graph::new(name, location)`, `with_vertex_type`, `with_edge_type`, `with_labels`, `with_extra_info` | OK |
| `GraphInfo::Load(path)` | read graph YAML and all vertex/edge YAMLs it names, from a path or URI | `Graph::open(path or URL)`, `Graph::open_at(location, file)` | OK |
| `GraphInfo::Load(input, relative_path)` | graph from YAML string, infos from a folder or URI | `GraphInfo::from_yaml`; `Graph::open_at` with the folder or store of the info files | OK |
| Load: missing graph `name` | C++ uses `graph` | the same | OK |
| Load: missing graph `prefix` | C++ uses the folder of the YAML path (or `relative_path`) | the folder of the graph file; a relative prefix is seen from there, an absolute path or a URL stands for itself | OK |
| `GraphInfo::AddVertex`, `AddEdge` | new graph with one more info; error if the type exists | `Graph::with_vertex_type`, `with_edge_type`: an error when the type is there | OK |
| `GraphInfo::RemoveVertex`, `RemoveEdge` | new graph without an info | `Graph::without_vertex_type`, `without_edge_type` | OK |
| `GraphInfo` getters: `GetName`, `GetLabels`, `GetPrefix`, `VertexInfoNum`, `EdgeInfoNum` | getters | fields `name`, `labels`, `prefix`, `vertices.len()`, `edges.len()` | OK |
| `GraphInfo::version` | parsed version | field `version` (text), `InfoVersion::parse` | OK |
| `GraphInfo::GetExtraInfo` | key/value map | field `extra_info: Vec<ExtraInfo>` and `metadata::GraphInfo::extra(key)` | OK |
| `GraphInfo::GetVertexInfo`, `GetEdgeInfo` | info by type (in memory) | `Graph::vertex_info`, `edge_info` | OK |
| `GraphInfo::GetVertexInfoIndex`, `GetEdgeInfoIndex` | index of a type | `Graph::vertex_index`, `edge_index` | OK |
| `GraphInfo::GetVertexInfoByIndex`, `GetEdgeInfoByIndex`, `GetVertexInfos`, `GetEdgeInfos` | infos in order | `Graph::vertex_infos`, `edge_infos` | OK |
| `GraphInfo::Dump` | YAML; vertices written as `<type>.vertex.yml`, edges as `<s>_<e>_<d>.edge.yml` | `Graph::save`, the same file names, to a folder or a store | OK |
| `GraphInfo::Save` | write YAML to path or URI | `Graph::save`, the same file names, to a folder or a store | OK |
| `GraphInfo::IsValidated` | name and prefix set, all infos valid, no duplicate types | `Graph::check` | OK |

## `types.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Type` ids `BOOL`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `STRING`, `DATE`, `TIMESTAMP`, `LIST` | data type ids | `types::DataType` variants `Bool`, `Int32`, `Int64`, `Float`, `Double`, `String`, `Date`, `Timestamp`, `List(Box<DataType>)` (plus `Time`, which C++ lacks) | OK |
| `Type::USER_DEFINED` and `DataType(Type, user_defined_type_name)` | user-defined type named in the version line | `DataType::UserDefined`: its column is written and read as it is | OK |
| `DataType` ctors (`DataType(id)`, `DataType(LIST, child)`) | build a type | enum variants, `DataType::List(Box::new(..))` | OK |
| `DataType::Equals`, `==`, `!=` | compare types | `#[derive(PartialEq, Eq)]` on `types::DataType` | OK |
| `DataType::id`, `value_type` | id, list item type | the enum itself; `match DataType::List(item)` | OK |
| `DataType::ToTypeName` | `int32`, `list<int32>`, user name | `types::DataType::name` | OK |
| `DataType::TypeNameToDataType` | name to type; error on unknown | `DataType` from the info file; a name that is neither of the format nor in the version is an error. `time`, not a C++ type, is read too | OK |
| `DataType::DataTypeToArrowDataType` | to Arrow type | `DataType::to_arrow`; text is `Utf8`, in C++ `LargeUtf8`. The files are the same | DIFFERS |
| `DataType::ArrowDataTypeToDataType` | from Arrow type | `DataType::from_arrow` | OK |
| `Timestamp`, `Date` | value wrappers | `writer::PropertyValue::Timestamp(i64)`, `writer::PropertyValue::Date(i32)` | OK |
| `AdjListType` enum | four adj list types | `types::AdjListType` | OK |
| `AdjListType` `operator\|`, `operator&` | bit flags | NOT NEEDED: Rust uses `AdjListType::is_ordered` / `aligned_by_src` | NOT NEEDED |
| `AdjListTypeToString` | `ordered_by_source` etc. | `types::AdjListType::dir_name` | OK |
| `OrderedAlignedToAdjListType(bool, string)` | from YAML fields | `AdjListInfo::adj_list_type`; `AdjListInfo::new(&adj_type, ..)`, `AdjListType::is_ordered`, `aligned_by_src` | OK |
| `AdjListTypeToOrderedAligned` | to `(ordered, aligned_by)` | `AdjListInfo::adj_list_type`; `AdjListInfo::new(&adj_type, ..)`, `AdjListType::is_ordered`, `aligned_by_src` | OK |
| `StringToFileType` | name to file type; error on unknown | a name that is not of the format is `FileType::Extension`, for formats of the user (`register_format`); one that is not registered is found by the checks, and an error when it is used | DIFFERS |
| `FileTypeToString` | file type name | `types::FileType::name` | OK |
| `StringToCardinality`, `CardinalityToString` | cardinality text | `Cardinality`, as the info files have it | OK |
| `SplitString` | split text | NOT NEEDED: `str::split` | NOT NEEDED |

## `label.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `read_parquet_file_and_get_valid_indices` with an AND predicate | vertices that have all given labels (one label chunk) | `reader::VertexReader::vertices_with_labels`, `vertices_with_label`; `collection::VerticesCollection::with_labels` (whole vertex type, chunks in parallel) | OK |
| `read_parquet_file_and_get_valid_indices` with any other predicate (OR, NOT, mixed) | label filter by a user function | `VertexReader::vertices_where_labels(&label("a").or(label("b")).and(!label("c")))`, `VerticesCollection::filter_labels` | OK |
| `QUERY_TYPE` (`COUNT`, `INDEX`, `BITMAP`, `ADAPTIVE`) | result form | the indices; a bitmap is made of them | NOT NEEDED |
| `BATCH_SIZE`, `SetBitmap` | helpers | NOT NEEDED: internal | NOT NEEDED |

## `expression.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Expression`, `Evaluate()` | filter tree; turns into an Arrow compute expression | `filter::Expr` (enum). The crate walks the tree itself and calls the compare kernels of arrow-rs, which has no expression engine like Acero | OK |
| `_Property(name)`, `_Property(Property)`, `ExpressionProperty` | column reference | `filter::property(name)`, `filter::Expr::Property` (by name only) | OK |
| `_Literal<bool>` | bool literal | `Expr::from(bool)` → `Expr::Value(PropertyValue::Bool)` | OK |
| `_Literal<int32_t>` | int32 literal | `Expr::from(i32)` | OK |
| `_Literal<int64_t>` | int64 literal | `Expr::from(i64)` | OK |
| `_Literal<float>` | float literal | `Expr::from(f32)` | OK |
| `_Literal<double>` | double literal | `Expr::from(f64)` | OK |
| `_Literal<std::string>`, `_Literal<const char*>` | string literal | `Expr::from(&str)`, `Expr::from(String)`. Rust also takes `PropertyValue::Date` / `Timestamp` (C++ has no date literal) | OK |
| `_Equal` | `=` | `Expr::eq` | OK |
| `_NotEqual` | `!=` | `Expr::ne` | OK |
| `_GreaterThan` | `>` | `Expr::gt` | OK |
| `_GreaterEqual` | `>=` | `Expr::ge` | OK |
| `_LessThan` | `<` | `Expr::lt` | OK |
| `_LessEqual` | `<=` | `Expr::le` | OK |
| `_And` | logical and | `Expr::and` (Kleene, like Arrow `and_kleene`) | OK |
| `_Or` | logical or | `Expr::or` (Kleene) | OK |
| `_Not` | logical not | `!expr` (`std::ops::Not`), `Expr::Not` | OK |
| (no `IsNull` in C++) | null test | Neither side has one. On both sides a row whose compared value is null is dropped, also under `Not` | NOT NEEDED |
| property vs property | compare two columns | `property("a").lt(property("b"))` | OK |
| number of one type vs another | mixed-type compare | Works. Rust compares int64 with double exactly; C++ lets Arrow cast (it can round past 2^53) | OK |
| filter on Parquet chunks | pushdown | C++: Arrow Dataset scanner (row-group stats). Rust: `VertexReader::select`, `EdgeReader::select`, `VerticesCollection::filter`, `EdgesCollection::filter`. It reads the filter columns first, skips the file when Parquet min/max stats rule out every row, and decodes the other columns only for the kept rows | OK |
| filter on CSV chunks | filter | C++ scanner filters after parsing. Rust reads the whole chunk, then masks it (same result) | OK |
| filter on ORC chunks | filter | C++ needs an `ARROW_ORC` build. Rust needs feature `orc`; it reads the whole chunk, then masks it | OK |
| filter on JSON chunks | filter | C++ `JsonFileFormat` scanner. Rust reads the whole chunk, then masks it | OK |
| column projection (`FilterOptions.columns`) | select columns | `VertexReader::select(columns, ..)`, `EdgeReader::select`, `VerticesCollection::columns`, `EdgesCollection::columns`, `io::read_chunk_columns`. Parquet decodes only those columns; other formats project after the read. Rust can mix columns from several property groups | OK |

## `fwd.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Result<T>`, `Status` forward | error type | NOT NEEDED: Rust uses `Result<T, GraphArError>` (`error::Result`) | NOT NEEDED |
| `IdType` (`int64_t`) | id / count type | NOT NEEDED: Rust uses `u64` for counts and indices, `i64` in the Arrow index columns | NOT NEEDED |
| `Cardinality` (`SINGLE`, `LIST`, `SET`) | property cardinality | `types::Cardinality` (`Single`, `List`, `Set`) | OK |
| `FileType` (`CSV`, `PARQUET`, `ORC`, `JSON`) | chunk format | `types::FileType` (`Csv`, `Parquet`, `Orc`, read and written with feature `orc`, `Json`, plus `Extension`) | OK |
| `SelectType` (`PROPERTIES`, `LABELS`) | what an Arrow chunk reader reads | NOT NEEDED: separate methods (`reader::VertexReader::read_property_group`, `read_labels`) | NOT NEEDED |
| `GetChunkVersion` (`AUTO`, `V1`, `V2`) | scanner or FileReader inside the chunk reader | NOT NEEDED: C++ implementation choice | NOT NEEDED |
| `PropertyGroupVector`, `AdjacentListVector`, `VertexInfoVector`, `EdgeInfoVector` | vector aliases | NOT NEEDED: `Vec<..>` | NOT NEEDED |
| `CreatePropertyGroup` | factory; nullptr for no properties | the constructors, with `check_vertex_info`, `check_edge_info`, `Graph::check` for what is wrong | OK |
| `CreateAdjacentList` | factory | the constructors, with `check_vertex_info`, `check_edge_info`, `Graph::check` for what is wrong | OK |
| `CreateVertexInfo` | factory; nullptr for empty type or chunk_size <= 0 | the constructors, with `check_vertex_info`, `check_edge_info`, `Graph::check` for what is wrong | OK |
| `CreateEdgeInfo` | factory; nullptr for empty names, sizes <= 0, no adj list | the constructors, with `check_vertex_info`, `check_edge_info`, `Graph::check` for what is wrong | OK |
| `CreateGraphInfo` | factory; nullptr for empty name | the constructors, with `check_vertex_info`, `check_edge_info`, `Graph::check` for what is wrong | OK |
| `boolean()`, `int32()`, `int64()`, `float32()`, `float64()`, `string()`, `date()`, `timestamp()`, `list(t)` | type factories | `types::DataType::Bool`, `Int32`, `Int64`, `Float`, `Double`, `String`, `Date`, `Timestamp`, `List(Box::new(t))` | OK |
| `util::Filter`, `util::ColumnNames`, `util::FilterOptions` forward | filter / column args | NOT NEEDED here: `filter::Expr` and `&[&str]`; `expression.h` has its own table above | NOT NEEDED |

## `filesystem.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `FileSystem(arrow_fs)` ctor | wrap an Arrow filesystem | `storage::ChunkStore::new(Arc<dyn ObjectStore>, prefix)`; local folder: `Location::folder` / `storage::ChunkStore::local` | OK |
| `FileSystemFromUriOrPath` | path or URI (`file://`, `s3://`, `gs://`, `hdfs://`) in one call, plus the path part | `Location::from_path_or_url`; with feature `hdfs` also `hdfs://` | OK |
| `ReadFileToTable(path, file_type, FilterOptions)` | read one chunk file with filter and columns | `VertexReader::select_chunk`, `EdgeReader::select` | OK |
| `ReadFileToTable(path, file_type, column_names)` | read some columns | `io::read_chunk_columns` | OK |
| `ReadFileToValue<std::string>`, `ReadFileToValue<IdType>` | read text / a count file | `Location::read`, `Location::read_count`, `io::read_count`, `storage::ChunkStore::get_bytes`, `ChunkStore::read_count` | OK |
| `WriteValueToFile<std::string>`, `WriteValueToFile<IdType>` | write text / a count file | `io::write_count`, `storage::ChunkStore::write_count`, `ChunkStore::put_bytes` | OK |
| `WriteTableToFile(table, file_type, path, WriterOptions)` | write a chunk with writer options (compression etc.) | `Location::write_chunk(rel, file_type, batches, &options)` | OK |
| `WriteLabelTableToFile` | write a label chunk (Parquet, bool columns) | `VertexWriter::write_labels` | OK |
| `CopyFile` | copy a file in the filesystem | `Location::copy` | OK |
| `GetFileNumOfDir(dir, recursive)` | count files in a folder | `Location::files(dir)`, their names | OK |
| `InitializeS3`, `FinalizeS3` | global S3 setup | NOT NEEDED: `object_store` needs no global init | NOT NEEDED |

## `writer_util.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `WriterOptions`, `DefaultWriterOption()`, `WriterOptions(csv, parquet, orc)`, `setCsvOption` / `setParquetOption` / `setOrcOption` | per-format writer settings | `WriterOptions` with `CsvOptions`, `ParquetOptions`, `OrcOptions` | OK |
| `CSVOptionBuilder::include_header` | header on/off | `CsvOptions::header` | OK |
| `CSVOptionBuilder::delimiter` | field separator | `CsvOptions::delimiter` | OK |
| `CSVOptionBuilder::null_string`, `eol`, `quoting_style` | null text, line end, quoting | `CsvOptions::null`, `crlf`, `quote_style`. The readers take the same (`with_csv`); C++ cannot read such files | OK |
| `CSVOptionBuilder::batch_size`, `io_context` | Arrow C++ write tuning | output bytes do not change | NOT NEEDED |
| `ParquetOptionBuilder::compression`, `compression_level`, `column_compression`, `column_compression_level` | compression | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::enable_dictionary`, `dictionary_pagesize_limit`, `encoding`, `column_encoding` | encodings | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::max_row_group_length`, `data_pagesize`, `write_batch_size` | row group / page sizes | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::enable_statistics`, `column_statistics`, `max_statistics_size`, `column_max_statistics_size` | statistics | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::enable_write_page_index`, `column_write_page_index`, `sorting_columns` | page index, sort metadata | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::version`, `data_page_version` | format versions | `ParquetOptions`: all of parquet-rs `WriterProperties`, for the file or a column | OK |
| `ParquetOptionBuilder::encryption_properties` | Parquet encryption | the same, feature `encryption` | OK |
| `ParquetOptionBuilder::coerce_timestamps`, `allow_truncated_timestamps`, `enable_deprecated_int96_timestamps`, `store_schema`, `compliant_nested_types` | Arrow-to-Parquet mapping | `WriterProperties::set_coerce_types`, `ParquetOptions::skip_arrow_schema`. INT96 timestamps, deprecated in Parquet, are not written | DIFFERS |
| `ParquetOptionBuilder::use_threads`, `executor` | C++ threading | not needed: C++ threading only | NOT NEEDED |
| `ParquetOptionBuilder::enable_store_decimal_as_integer` | decimals | GraphAr has no decimal type | NOT NEEDED |
| `ORCOptionBuilder::compression` | ORC compression | `OrcOptions::compression` | OK |
| `ORCOptionBuilder::stripe_size`, `batch_size` | stripe / batch size | `OrcOptions::stripe_size`, `batch_size` | OK |
| `ORCOptionBuilder::file_version`, `bloom_filter_columns`, `bloom_filter_fpp` | version, bloom filters | `OrcOptions::bloom_filters`, `bloom_filter_fpp`. The old file version 0.11 is not written, only 0.12, as C++ does without the option | DIFFERS |
| `ORCOptionBuilder::compression_block_size`, `compression_strategy`, `row_index_stride`, `padding_tolerance`, `dictionary_key_size_threshold` | ORC tuning | C++ stores these but `getOrcOption` never passes them to the writer, so they have no effect | NOT NEEDED |
| `getCsvOption`, `getParquetWriterProperties`, `getArrowWriterProperties`, `getParquetMaxRowGroupLength`, `getOrcOption` | turn options into Arrow structs | Arrow plumbing | NOT NEEDED |
| `ValidateLevel` (incl. `default_validate`) | choose how much a write checks | `ValidateLevel`: `None`, `Weak`, `Strong`, on every writer and builder. The default is `Weak`, in C++ it is none | OK |
| `ValidateLevel::no_validate` | skip checks | Rust's fixed checks are cheap; turning them off gives nothing | NOT NEEDED |
| `ValidateLevel::weak_validate` | C++: counts/indices not negative, property group and adj list type exist, table rows ≤ chunk size, builder not already dumped | `ValidateLevel::Weak`, and more: an edge of a vertex that does not exist, a value or a column the property cannot hold | OK |
| `ValidateLevel::strong_validate` | C++: every property column there with its declared type, builder values of the declared type, SET values unique, index/offset columns int64 | `ValidateLevel::Strong` | OK |

## `reader_util.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `util::FilterOptions{filter, columns}` | filter + projection bundle | the `filter: Option<&Expr>` and `columns: &[&str]` arguments of `VertexReader::select` / `EdgeReader::select` | OK |
| `util::CheckFilterOptions` | check that filter columns are in the group | checked inside `select` (an unknown name gives `GraphArError::PropertyNotFound`); no separate public call | NOT NEEDED |
| `util::GetAdjListOffsetOfVertex` | edge row range of a vertex | `reader::EdgeReader::edge_range` (gives vertex chunk, begin, end) | OK |
| `util::GetVertexChunkNum(prefix, vertex_info)` | vertex chunk count | `VertexReader::chunk_count`, `VertexInfo::chunk_count(vertex_count)` | OK |
| `util::GetVertexNum(prefix, vertex_info)` | vertex count | `VertexReader::open` + `vertex_count`, or `Location::read_count(info.vertex_count_path())` | OK |
| `util::GetVertexChunkNum(prefix, edge_info, adj)` | vertex chunk count of an adj list | `EdgeReader::vertex_chunk_count` | OK |
| `util::GetVertexNum(prefix, edge_info, adj)` | vertex count of an adj list | `Location::read_count(edge_info.vertex_count_path(adj)?)` | OK |
| `util::GetEdgeChunkNum(prefix, edge_info, adj, vc)` | edge chunk count of a vertex chunk | `EdgeReader::edge_chunk_count` | OK |
| `util::GetEdgeNum(prefix, edge_info, adj, vc)` | edge count of a vertex chunk | `EdgeReader::edge_count(adj, vc)`. `EdgesCollection::vertex_chunks(vc..vc+1).size()` also falls back to the last offset | OK |

## `version_parser.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `InfoVersion::Parse` | parse `gar/v1` and `gar/v1 (t1,t2)`; error on bad text | `InfoVersion::parse` | OK |
| `InfoVersion` ctors, `version`, `user_define_types`, `ToString`, `==` | version number, user types, text | `InfoVersion::version`, `user_types`, `Display` | OK |
| `InfoVersion::CheckType` | is a type name allowed by this version | `InfoVersion::has_type` | OK |

## `high-level/graph_reader.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Vertex::id()` | vertex index | `collection::VertexRow::id` | OK |
| `Vertex::property<T>(name)` | typed property | `VertexRow::get::<T>`, `VertexRow::value` (int32 can be taken as i64, float as f64; a list comes as `Vec<PropertyValue>`) | OK |
| `Vertex::IsValid(name)` | value not null | `VertexRow::value(name)` gives `None` for null; an unknown name gives `PropertyNotFound` (C++ throws) | OK |
| `Vertex::label<T>()`, `VertexIter::label()`, `VertexIter::hasLabel(label)` | labels of a vertex | `VertexRow::labels`, `VertexRow::has_label` | OK |
| `Edge::source()`, `Edge::destination()` | edge ends | `collection::EdgeRow::source`, `EdgeRow::destination` | OK |
| `Edge::property<T>(name)`, `Edge::IsValid(name)` | edge property | `EdgeRow::get`, `EdgeRow::value` | OK |
| `VertexIter` (`*`, `++`, `==`, `id()`, `property<T>()`) | walk vertices | `collection::Vertices` (`Iterator` of `Result<VertexRow>`) from `VerticesCollection::iter` | OK |
| `VertexIter + n`, `+=` | jump ahead | `VerticesCollection::find(id)`, `VerticesCollection::ids` | OK |
| `VerticesCollection::begin`, `end`, `size` | walk, count | `VerticesCollection::iter`, `VerticesCollection::size` (from `VertexReader::vertices`) | OK |
| `VerticesCollection::find(id)` | one vertex | `VerticesCollection::find` (gives `None` when `id` is not in a filtered collection; C++ ignores the filter) | OK |
| `GetVertexInfo`, `GetPrefix` | accessors | `VertexReader::vertex_info` | OK |
| `filter(labels)`, `verticesWithLabel` (from GraphInfo or from a collection), `verticesWithMultipleLabels` (both) | by label | `VerticesCollection::with_label`, `with_labels` (can be chained) | OK |
| `filter_by_acero`, `verticesWithLabelbyAcero`, `verticesWithMultipleLabelsbyAcero` | the same, done by Acero | a second C++ engine for the same result | NOT NEEDED |
| `filter(property_name, expr)`, `verticesWithProperty` (both) | by property | `VerticesCollection::filter(&Expr)` | OK |
| `VerticesCollection::Make(graph_info, type)` | factory from GraphInfo | `Graph::vertices(type)?.vertices()`, `Graph::edges(..)?.edges(&t)?` | OK |
| `EdgeIter` (`*`, `++`, `source()`, `destination()`, `property<T>()`) | walk edges | `collection::Edges` (`Iterator` of `Result<EdgeRow>`) from `EdgesCollection::iter` | OK |
| `EdgeIter::global_chunk_index`, `cur_offset`, `to_begin`, `is_end` | cursor state | call `iter()` again | NOT NEEDED |
| `EdgeIter::first_src`, `first_dst`, `next_src`, `next_dst` | walk one vertex's edges | `EdgesCollection::source(v)` / `destination(v)` then `iter()` | OK |
| `EdgesCollection::begin`, `end`, `size` | walk, count | `EdgesCollection::iter`, `EdgesCollection::size` (from `EdgeReader::edges(adj)`) | OK |
| `find_src(id, from)`, `find_dst(id, from)` | first edge of a vertex | `EdgesCollection::source(v)` / `destination(v)`: a collection of only those edges, not a position in the full walk. On the aligned side Rust reads only that vertex chunk: in an ordered list, with no other filter, the rows that the offsets name, else all rows with a filter | OK |
| `EdgesCollection::Make(graph_info, src, edge, dst, adj, vc_begin, vc_end)` | factory from GraphInfo | `Graph::vertices(type)?.vertices()`, `Graph::edges(..)?.edges(&t)?` | OK |
| `OBSEdgeCollection`, `OBDEdgesCollection`, `UBSEdgesCollection`, `UBDEdgesCollection` | one class per adj list type | one `collection::EdgesCollection` for all four | OK |

## `high-level/vertices_builder.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `builder::Vertex()`, `Vertex(id)`, `SetId`, `GetId`, `HasId` | vertex with id | the order of `add_vertex`, or `add_vertex_at(index, v)` | OK |
| `builder::Vertex::AddProperty(name, val)` | set property | `writer::Vertex::add_property(name, PropertyValue)` (typed value, not `std::any`) | OK |
| `builder::Vertex::AddProperty(cardinality, name, val)` | append to a LIST / SET property | `append_property`; `ValidateLevel::Strong` finds a value that stands twice in a set | OK |
| `builder::Vertex::GetProperty`, `ContainProperty` | read property | `writer::Vertex::get` | OK |
| `builder::Vertex::GetProperties`, `Empty`, `IsMultiProperty` | list all properties | `properties`, `is_empty`; a list is `PropertyValue::List` | OK |
| `builder::Vertex::ValidatePropertyType<T>`, `ValidateMultiProperty`, `ValidateMultiPropertySet` | type / set checks | part of `ValidateLevel`, at `dump` | OK |
| `VerticesBuilder(vertex_info, prefix, start_vertex_index, options, validate)`, `Make(vertex_info, ...)` (both) | builder | `VerticesBuilder::new(info, location)`, `starting_at`, `with_options`, `with_validate` | OK |
| `VerticesBuilder::Make(graph_info, type, ...)` (both) | factory from GraphInfo | `Graph::vertices_builder` | OK |
| `start_vertex_index` | write vertices from chunk k on | `VerticesBuilder::starting_at` | OK |
| `VerticesBuilder::AddVertex(v)` | add vertex | `VerticesBuilder::add_vertex`; the checks come at `dump` | OK |
| `VerticesBuilder::AddVertex(v, index)` | add at an index | `VerticesBuilder::add_vertex_at` | OK |
| `VerticesBuilder::AddPropertyColumn(name, values)` | set a property for all vertices | `add_property_column` | OK |
| `VerticesBuilder::GetNum()` | count | `VerticesBuilder::vertex_count` | OK |
| `VerticesBuilder::Clear()` | drop buffer | `dump` empties the buffer; make a new builder to drop it | NOT NEEDED |
| `SetWriterOptions`, `GetWriterOptions`, `SetValidateLevel`, `GetValidateLevel` | settings | `with_options`, `with_validate`, `with_threads` | OK |
| `VerticesBuilder::Dump()` | write chunks + `vertex_count` | `VerticesBuilder::dump` (chunks with index column, `vertex_count`, label chunks from `Vertex::add_label`; C++ builder has no labels). A value of another type is an error, see `ValidateLevel` | OK |
| writing CSV / Parquet / ORC / JSON | output formats | the group's `file_type`: Parquet, CSV, JSON, ORC (feature `orc`). C++ cannot write JSON (`WriteTableToFile` refuses it) | OK |
| LIST property in an ORC group | ORC list columns | written; orc-rust with a LIST writer of ours | OK |

## `high-level/edges_builder.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `builder::Edge(src, dst)`, `GetSource`, `GetDestination` | edge | `writer::Edge::new`, public fields `src`, `dst` | OK |
| `builder::Edge::AddProperty`, `GetProperty`, `ContainProperty` | properties | `writer::Edge::add_property`, `writer::Edge::get` | OK |
| `builder::Edge::Empty`, `GetProperties` | list all properties | `properties`, `is_empty`; a list is `PropertyValue::List` | OK |
| `cmp_src`, `cmp_dst`, `PairIdHash` | sort / hash helpers | internal helpers | NOT NEEDED |
| `EdgesBuilder(edge_info, prefix, adj, num_vertices, options, validate)`, `Make(edge_info, ...)` (both) | builder | `EdgesBuilder::new(info, location, adj_type, vertex_count)`, `with_options`, `with_validate` | OK |
| `EdgesBuilder::Make(graph_info, src, edge, dst, ...)` (both) | factory from GraphInfo | `Graph::edges_builder` | OK |
| `EdgesBuilder::AddEdge(e)` | add edge | `EdgesBuilder::add_edge` (never fails) | OK |
| `EdgesBuilder::AddPropertyColumn(name, values)` | property for all edges, in order | `add_property_column` | OK |
| `EdgesBuilder::AddPropertyColumn(name, map of (src, dst) → value)` | property by edge ends | `EdgesBuilder::add_property_by_ends` | OK |
| `EdgesBuilder::GetNum()` | edge count | `EdgesBuilder::edge_count` | OK |
| `EdgesBuilder::Clear()` | drop buffer | `dump` empties it; make a new builder | NOT NEEDED |
| `SetWriterOptions`, `GetWriterOptions`, `SetValidateLevel`, `GetValidateLevel` | settings | `with_options`, `with_validate`, `with_threads` | OK |
| `EdgesBuilder::Dump()` | write adj list, properties, offsets, counts | `EdgesBuilder::dump` → `write_edge_table` (adj chunks, property groups, offsets for ordered lists, `edge_count<N>`, `vertex_count`). An edge with an end past the vertex count is an error, see `ValidateLevel` | OK |
| LIST property in an ORC group | ORC list columns | written; orc-rust with a LIST writer of ours | OK |

## `arrow/chunk_reader.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `VertexPropertyArrowChunkReader(vertex_info, property_group, prefix, options)`, `Make(vertex_info, property_group, prefix, options)` | reader of one group | `reader::VertexReader::new` / `VertexReader::open` (one reader for all groups; you pass the group to each read) | OK |
| `VertexPropertyArrowChunkReader(vertex_info, property_group, property_names, prefix)`, `Make(..., property_names, ...)` | reader of some properties | `VertexReader::select(columns, None)`, `VertexReader::read_property` | OK |
| `Make(graph_info, type, property_group / property_name / names + SelectType)`, `MakeForProperties`, `MakeForLabels` | factory from GraphInfo | `Graph::vertices` | OK |
| `VertexPropertyArrowChunkReader(vertex_info, labels, prefix)`, `Make(vertex_info, labels, prefix)` | label reader | `VertexReader::read_labels`, `VertexReader::vertices_with_labels`, `VertexReader::labels_of` | OK |
| `seek(id)` + `GetChunk()` | rows of a chunk from vertex `id` on | `VertexReader::read_group_rows(group, from..to)` | OK |
| `next_chunk()` | go to the next chunk | `reader::VertexChunkIter` (an `Iterator` over the chunks of one group) | OK |
| `GetChunkNum()` | chunk count | `VertexReader::chunk_count` | OK |
| `GetChunk(GetChunkVersion::V1/V2/AUTO)` | scanner vs Parquet FileReader | Rust picks the path per format itself | NOT NEEDED |
| `GetLabelChunk()` | label table of one chunk | `VertexReader::read_label_chunk` | OK |
| `Filter(filter)` | row filter | `VertexReader::select`, `select_chunk`, `vertices_where` | OK |
| `Select(columns)` | projection | `VertexReader::select` (columns from any groups; `_graphArVertexIndex` comes first) | OK |
| read through `FileSystem` (local, S3, HDFS) | where chunks live | `Location`, `storage::ChunkStore::from_url` (`file://`, `s3://`, `gs://`, `az://`, `http(s)://`; `hdfs://` / `viewfs://` with feature `hdfs`), passed to any reader through `IntoLocation` | OK |
| `AdjListArrowChunkReader(edge_info, adj, prefix)`, `Make(edge_info, adj, prefix)` | adj list reader | `reader::EdgeReader::new` / `EdgeReader::open` | OK |
| `Make(graph_info, src, edge, dst, adj, ...)` (adj, offset and property readers) | factory from GraphInfo | `Graph::edges` | OK |
| `AdjListArrowChunkReader::seek_chunk_index(vc, chunk)` + `GetChunk()` | one adj chunk | `EdgeReader::read_adj_list(adj, vc)` (all edge chunks of a vertex chunk), or `EdgeReader::read_adj_list_rows(adj, vc, begin, end, cols)` for one edge chunk | OK |
| `AdjListArrowChunkReader::seek(offset)` | jump to edge row | `EdgeReader::read_adj_list_rows` | OK |
| `AdjListArrowChunkReader::seek_src(id)`, `seek_dst(id)` | jump to a vertex's edges | `EdgeReader::edge_range` + `read_adj_list_rows`, `EdgeReader::neighbors` (ordered lists); `EdgesCollection::source` / `destination` (any list) | OK |
| `AdjListArrowChunkReader::next_chunk()` | walk chunks | `EdgeReader::iter_vertex_chunks`, `EdgeReader::read_all_adj_lists` (per vertex chunk, not per edge chunk) | OK |
| `AdjListArrowChunkReader::GetRowNumOfChunk()` | rows in the current chunk | the batches carry `num_rows()` | NOT NEEDED |
| copy constructors / `operator=` of the edge readers | copy a cursor | readers are used by `&self` and shared by reference | NOT NEEDED |
| `AdjListOffsetArrowChunkReader(...)`, `Make(edge_info, adj, prefix)`, `seek(id)`, `GetChunk()` | offset chunk | `EdgeReader::read_offset(adj, vc)`, `EdgeReader::edge_range`, `EdgeReader::degrees` | OK |
| `AdjListOffsetArrowChunkReader::next_chunk()`, `GetChunkIndex()` | cursor | loop over the vertex chunk index | NOT NEEDED |
| `AdjListPropertyArrowChunkReader(...)`, `Make(edge_info, property_group, adj, prefix, options)` | edge property reader | `EdgeReader::read_property_group(adj, group, vc)` | OK |
| `AdjListPropertyArrowChunkReader::seek`, `seek_src`, `seek_dst`, `seek_chunk_index`, `next_chunk`, `GetChunk` | cursor over property rows | `EdgeReader::read_property_rows(adj, group, vc, begin, end, cols)` with `edge_range`; loop over `vc` with `read_property_group` | OK |
| `AdjListPropertyArrowChunkReader::Filter`, `Select` | edge filter / projection | `EdgeReader::select(adj, vc, columns, filter)` for a vertex chunk, `EdgeReader::select_all(adj, columns, filter)` for all of them (the filter can also use `SRC_INDEX_COL` / `DST_INDEX_COL`) | OK |

## `arrow/chunk_writer.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `VertexPropertyWriter(vertex_info, prefix, options, validate_level)`, `Make(vertex_info, prefix, ...)` | vertex chunk writer | `VertexWriter::new(info, location)` | OK |
| `VertexPropertyWriter::Make(graph_info, type, ...)` | factory from GraphInfo | `Graph::vertex_writer` | OK |
| writing to an S3 / HDFS prefix (all writers and builders) | remote output | every writer and builder takes a `Location`: a folder, S3, GCS, Azure, HDFS | OK |
| `SetValidateLevel`, `GetValidateLevel`, `setWriterOptions` (vertex and edge writer) | settings | `with_options`, `with_validate`, `with_threads` | OK |
| `VertexPropertyWriter::WriteVerticesNum` | write `vertex_count` | `VertexWriter::write_count(n)`; `write_vertex_table` also writes it | OK |
| `VertexPropertyWriter::WriteChunk(table, property_group, chunk_index)` | write one chunk of one group | `VertexWriter::write_group(group, table, chunk)` | OK |
| `VertexPropertyWriter::WriteChunk(table, chunk_index)` | one chunk of every group | `VertexWriter::write_table_from(table, chunk)` | OK |
| `VertexPropertyWriter::WriteTable(table, property_group, start_chunk_index)` | write one group only | `VertexWriter::write_group(group, table, chunk)` | OK |
| `VertexPropertyWriter::WriteTable(table, start_chunk_index)` | write all groups from chunk k on | `VertexWriter::write_table_from(table, chunk)` | OK |
| `VertexPropertyWriter::WriteLabelTable`, `WriteLabelChunk` | write label chunks | `VertexWriter::write_labels(table, chunk)` | OK |
| `VertexPropertyWriter::GetLabelTable` | `:LABEL` text → bool table | done inside `write_vertex_table` | NOT NEEDED |
| `VertexPropertyWriter::GetLabelTableAndRandomlyAddLabels` | random labels | test helper | NOT NEEDED |
| `VertexPropertyWriter::AddIndexColumn` | add `_graphArVertexIndex` | the writers add it themselves | NOT NEEDED |
| `EdgeChunkWriter(edge_info, prefix, adj, options, validate_level)`, `Make(edge_info, ...)` | edge chunk writer | `EdgeWriter::new(info, location, adj_type)` | OK |
| `EdgeChunkWriter::Make(graph_info, src, edge, dst, adj, ...)` | factory from GraphInfo | `Graph::edge_writer` | OK |
| `EdgeChunkWriter::WriteEdgesNum` | write `edge_count<N>` | `EdgeWriter::write_edge_count(vc, n)`; `write_edge_table` also writes it | OK |
| `EdgeChunkWriter::WriteVerticesNum` | write adj list `vertex_count` | `EdgeWriter::write_vertex_count(n)`; `write_edge_table` also writes it | OK |
| `EdgeChunkWriter::WriteOffsetChunk(table, vc)` | write an offset chunk | `EdgeWriter::write_offsets` | OK |
| `EdgeChunkWriter::WriteAdjListChunk`, `WritePropertyChunk` (both), `WriteChunk` | write one edge chunk | `EdgeWriter::write_adj_list`, `write_group`, as the table stands | OK |
| `EdgeChunkWriter::WriteAdjListTable`, `WritePropertyTable` (both), `WriteTable(table, vc, start_chunk)` | write one vertex chunk's edges, as given | `EdgeWriter::write_adj_list`, `write_group`, as the table stands | OK |
| `EdgeChunkWriter::SortAndWriteAdjListTable`, `SortAndWritePropertyTable` (both), `SortAndWriteTable` | sort, then write one vertex chunk | `EdgeWriter::sort`; `write_vertex_chunk` sorts and writes every file of the chunk, `write_table` the whole list | OK |

## `chunk_info_reader.h`

These classes give chunk file paths, not data. Rust has the path helpers and data readers, but no cursor that gives paths.

| C++ | what | Rust | state |
|---|---|---|---|
| `VertexPropertyChunkInfoReader` ctor, `Make(vertex_info, group, prefix)`, `Make(graph_info, type, group)`, `Make(graph_info, type, property_name)` | path cursor for one vertex property group | `VertexReader::chunk_files`, `chunk_file_of(group, v)` | OK |
| `VertexPropertyChunkInfoReader::seek(id)`, `GetChunk`, `next_chunk`, `GetChunkNum` | chunk of a vertex id, its path, next, count | `VertexReader::chunk_files`, `chunk_file_of(group, v)` | OK |
| `AdjListChunkInfoReader` ctor, `Make(edge_info, adj_type, prefix)`, `Make(graph_info, src, edge, dst, adj_type)` | path cursor for adj list chunks | `EdgeReader::adj_list_files` | OK |
| `AdjListChunkInfoReader::seek_src`, `seek_dst`, `seek(offset)` | chunk of a vertex's first edge (offsets for ordered), or of an edge offset | `EdgeReader::adj_list_file_of(&t, v)` | OK |
| `AdjListChunkInfoReader::GetChunk`, `next_chunk` | path, then next chunk across vertex chunks (uses `edge_count<N>`) | `EdgeReader::adj_list_files` | OK |
| `AdjListOffsetChunkInfoReader` ctor, `Make` (2 forms), `seek(id)`, `GetChunk`, `next_chunk` | path cursor for offset chunks (ordered only) | `EdgeReader::offset_file` | OK |
| `AdjListPropertyChunkInfoReader` ctor, `Make` (3 forms) | path cursor for edge property chunks | `EdgeReader::property_files` | OK |
| `AdjListPropertyChunkInfoReader::seek_src`, `seek_dst`, `seek`, `GetChunk`, `next_chunk` | as for adj list, with property chunk paths | `EdgeReader::property_files` | OK |

## `chunk_info_writer.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `VertexChunkInfoWriter` ctor `(vertex_info, prefix, validate_level)` | writer that puts ready chunk files in place (path or URI) | `VertexWriter::put_chunk`, `EdgeWriter::put_adj_list_chunk`, `put_offset_chunk`, `put_property_chunk` | OK |
| `VertexChunkInfoWriter::WriteChunk(file_name, group, chunk_index, validate_level)` | copy a ready file to `<prefix><group dir>chunk<N>` after checks | `VertexWriter::put_chunk`, `EdgeWriter::put_adj_list_chunk`, `put_offset_chunk`, `put_property_chunk` | OK |
| `EdgeChunkInfoWriter` (ctor, `WriteAdjListChunk`, `WriteOffsetChunk`, `WritePropertyChunk`) | copy ready adj list / offset / property chunk files in place | NOT NEEDED: C++ declares the class with no `public:` section, so no C++ user can call it. Rust has it: `EdgeWriter::put_adj_list_chunk`, `put_offset_chunk`, `put_property_chunk` | NOT NEEDED |
| `ValidateLevel` (`no_validate`, `default_validate`, `weak_validate`, `strong_validate`) | check level of the writers | NOT NEEDED here: defined in `writer_util.h`, see there | NOT NEEDED |

## `util.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Array<T>`, `Int32Array`, `Int64Array`, `FloatArray`, `DoubleArray`, `StringArray` | zero-copy views over Arrow buffers | NOT NEEDED: arrow-rs arrays (`PrimitiveArray::values`, `StringArray`) | NOT NEEDED |
| `EnsureComputeInitialized`, `EnsureDatasetInitialized` | init Arrow modules | NOT NEEDED: arrow-rs needs no init | NOT NEEDED |
| `util::IndexConverter`, `IndexPairToGlobalChunkIndex`, `GlobalChunkIndexToIndexPair` | (vertex chunk, edge chunk) to global edge chunk index and back | `EdgeReader::edge_chunk_numbers`: `number(vc, ec)`, `place(n)` | OK |
| `GetArrowColumnByName`, `GetArrowArrayByChunkIndex`, `GetArrowArrayData`, `CombineChunkedArray`, `GetFirstValueAsArray` | Arrow helpers | NOT NEEDED: arrow-rs (`RecordBatch::column_by_name`, `arrow::compute::concat`) | NOT NEEDED |
| `PathToDirectory` | folder of a path or URI | NOT NEEDED: `Path::parent` / `url::Url` | NOT NEEDED |
| `ConcatStringWithDelimiter` | join text | NOT NEEDED: `join` | NOT NEEDED |
| `ValueGetter<T>` | read a value from a raw buffer | NOT NEEDED: typed arrow-rs arrays | NOT NEEDED |
| `OpenParquetArrowReader` | open a Parquet reader | NOT NEEDED: `io::parquet::read`, `io::read_chunk` | NOT NEEDED |
| `REGULAR_SEPARATOR` (`_`) | name separator | NOT NEEDED: fixed `_` in Rust path code | NOT NEEDED |

Note: `GetVertexChunkNum`, `GetEdgeChunkNum`, `GetVertexNum`, `GetEdgeNum`, `GetAdjListOffsetOfVertex` are in `reader_util.h`, not `util.h`.

## `status.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Status`, `StatusCode`, `Status::OK`, `IOError`, `KeyError`, `TypeError`, `Invalid`, `IndexError`, `YamlError`, `ArrowError`, `UnknownError`, `IsKeyError` etc., `ok`, `message` | error value and codes | NOT NEEDED: Rust uses `Result<T, GraphArError>`; variants of `error::GraphArError` (`Io`, `Yaml`, `Arrow`, `MissingField`, `PropertyNotFound`, `ChunkOutOfRange`, `Other` ...) | NOT NEEDED |
| `GAR_RETURN_NOT_OK`, `GAR_RETURN_IF_`, `RETURN_NOT_ARROW_OK`, `GAR_RAISE_ERROR_IF_`, `GAR_RAISE_ERROR_NOT_OK` | error macros | NOT NEEDED: `?` operator | NOT NEEDED |

## `result.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `GAR_ASSIGN_OR_RAISE`, `GAR_ASSIGN_OR_RAISE_ERROR`, `GAR_RETURN_ON_ARROW_ERROR_AND_ASSIGN` (+ `_IMPL`, `_NAME`) | result macros | NOT NEEDED: `?` and `From` impls on `GraphArError` | NOT NEEDED |

## `general_params.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `GeneralParams::kVertexIndexCol`, `kSrcIndexCol`, `kDstIndexCol`, `kOffsetCol`, `kLabelCol` | reserved column names | `general_params::VERTEX_INDEX_COL`, `SRC_INDEX_COL`, `DST_INDEX_COL`, `OFFSET_COL`, `LABEL_COL` | OK |
| `GeneralParams::kPrimaryCol` (`_graphArPrimary`) | primary column name | NOT NEEDED: not used anywhere in upstream C++ | NOT NEEDED |

## `yaml.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `Yaml` class: `Load(string)`, `Load(iostream)`, `LoadFile`, `operator[]` | wrapper over mini-yaml | NOT NEEDED: serde + serde_yaml on the info types; YAML written by `metadata::to_yaml` | NOT NEEDED |

## `convert_to_arrow_type.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `TypeToArrowType<Type>`, `CTypeToArrowType<T>`, `CONVERT_TO_ARROW_TYPE` | compile-time map GraphAr type to Arrow type, array, builder | NOT NEEDED: arrow-rs generic types; runtime map is `types::DataType::to_arrow` (note: string is `Utf8` in Rust, `LargeUtf8` in C++) | NOT NEEDED |

## `macros.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `GAR_EXPAND`, `GAR_STRINGIFY`, `GAR_CONCAT`, `GAR_PREDICT_FALSE`, `GAR_PREDICT_TRUE` | build macros | NOT NEEDED: C++ only | NOT NEEDED |

## `api/info.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/info.h` | umbrella include of info headers | NOT NEEDED: crate root re-exports (`GraphInfo`, `VertexInfo`, `EdgeInfo`, `DataType` ...) in `lib.rs` | NOT NEEDED |

## `api/meta_reader.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/meta_reader.h` | umbrella include of `api/info.h` + `chunk_info_reader.h` | NOT NEEDED: Rust modules; the readers themselves are rows above | NOT NEEDED |

## `api/meta_writer.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/meta_writer.h` | umbrella include of `api/info.h` + `chunk_info_writer.h` | NOT NEEDED: Rust modules; the writers themselves are rows above | NOT NEEDED |

## `api/arrow_reader.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/arrow_reader.h` | includes `api/info.h`, `arrow/chunk_reader.h`, `expression.h` | modules `reader`, `filter`, `metadata`; re-exports `VertexReader`, `EdgeReader`, `Expr`, `property` in `lib.rs` | OK |

## `api/arrow_writer.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/arrow_writer.h` | includes `api/info.h`, `arrow/chunk_writer.h` | modules `writer`, `io`; re-exports `write_vertex_table`, `write_edge_table` | OK |

## `api/high_level_reader.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/high_level_reader.h` | includes `api/info.h`, `high-level/graph_reader.h` | module `collection`; re-exports `VerticesCollection`, `EdgesCollection`, `VertexRow`, `EdgeRow` | OK |

## `api/high_level_writer.h`

| C++ | what | Rust | state |
|---|---|---|---|
| `api/high_level_writer.h` | includes `api/info.h`, `high-level/vertices_builder.h`, `high-level/edges_builder.h` | module `writer`; re-exports `VerticesBuilder`, `EdgesBuilder`, `Vertex`, `Edge`, `PropertyValue` | OK |
