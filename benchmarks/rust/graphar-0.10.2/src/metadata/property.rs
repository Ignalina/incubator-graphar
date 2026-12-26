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

//! //! Properties, and the groups of them whose columns are in the same files.

use arrow_schema::Schema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::types::{Cardinality, DataType, FileType};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "PropertyFile", into = "PropertyFile")]
pub struct Property {
    pub name: String,
    pub data_type: DataType,
    pub is_primary: bool,
    /// Whether a row can have no value. `true` in an info file that does not say, and never
    /// for a primary property, as in GraphAr C++.
    pub is_nullable: bool,
    pub cardinality: Cardinality,
}

/// A property as an info file has it.
#[derive(Serialize, Deserialize)]
struct PropertyFile {
    name: String,
    data_type: DataType,
    #[serde(default)]
    is_primary: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    is_nullable: Option<bool>,
    #[serde(default, skip_serializing_if = "Cardinality::is_single")]
    cardinality: Cardinality,
}

impl From<PropertyFile> for Property {
    fn from(p: PropertyFile) -> Self {
        Self {
            name: p.name,
            data_type: p.data_type,
            is_primary: p.is_primary,
            is_nullable: !p.is_primary && p.is_nullable.unwrap_or(true),
            cardinality: p.cardinality,
        }
    }
}

impl From<Property> for PropertyFile {
    fn from(p: Property) -> Self {
        Self {
            name: p.name,
            data_type: p.data_type,
            is_primary: p.is_primary,
            is_nullable: (!p.is_nullable).then_some(false),
            cardinality: p.cardinality,
        }
    }
}

impl Property {
    pub fn new(name: impl Into<String>, data_type: DataType) -> Self {
        Self {
            name: name.into(),
            data_type,
            is_primary: false,
            is_nullable: true,
            cardinality: Cardinality::Single,
        }
    }

    pub fn primary(mut self) -> Self {
        self.is_primary = true;
        self.is_nullable = false;
        self
    }

    pub fn with_cardinality(mut self, cardinality: Cardinality) -> Self {
        self.cardinality = cardinality;
        self
    }

    /// The type of the property's column: a list of `data_type` when a row can have many
    /// values.
    pub fn value_type(&self) -> DataType {
        if self.cardinality.is_single() {
            self.data_type.clone()
        } else {
            DataType::List(Box::new(self.data_type.clone()))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropertyGroup {
    pub properties: Vec<Property>,
    pub file_type: FileType,
    /// The folder of the group under the prefix of its type. Without one it is made of the names of
    /// the properties, see [`dir_name`](PropertyGroup::dir_name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
}

/// Two groups are equal when they have the same properties in the same files: a prefix that
/// is left out is the one it stands for.
impl PartialEq for PropertyGroup {
    fn eq(&self, other: &Self) -> bool {
        let folder = |g: &Self| g.dir_name().trim_end_matches('/').to_string();
        self.properties == other.properties
            && self.file_type == other.file_type
            && folder(self) == folder(other)
    }
}

impl Eq for PropertyGroup {}

impl PropertyGroup {
    pub fn new(properties: Vec<Property>, file_type: FileType) -> Self {
        Self {
            properties,
            file_type,
            prefix: None,
        }
    }

    /// The folder of the group: its `prefix` when it has one, else the names of its properties
    /// joined by `_`.
    pub fn dir_name(&self) -> String {
        self.prefix.clone().unwrap_or_else(|| {
            self.properties
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join("_")
        })
    }

    pub fn arrow_schema(&self) -> Arc<Schema> {
        let fields: Vec<_> = self
            .properties
            .iter()
            .map(|p| p.value_type().to_arrow(&p.name, p.is_nullable))
            .collect();
        Arc::new(Schema::new(fields))
    }

    pub fn has_property(&self, name: &str) -> bool {
        self.properties.iter().any(|p| p.name == name)
    }

    pub fn primary_key(&self) -> Option<&Property> {
        self.properties.iter().find(|p| p.is_primary)
    }
}
