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

//! //! The version of an info file, with the names of the user's own types.

use std::fmt;

use serde::{Deserialize, Deserializer};

use crate::{
    error::{GraphArError, Result},
    metadata::PropertyGroup,
    types::DataType,
};

/// The `version` of an info file: the format's number, and the names of types the format does
/// not have, which the user defines: `gar/v1 (money,point)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InfoVersion {
    version: u32,
    user_types: Vec<String>,
}

impl Default for InfoVersion {
    fn default() -> Self {
        Self {
            version: 1,
            user_types: Vec::new(),
        }
    }
}

impl InfoVersion {
    /// Read a version text. A version this crate does not know is an error.
    pub fn parse(text: &str) -> Result<Self> {
        let wrong = || GraphArError::InvalidVersion(text.to_string());
        let rest = text.trim().strip_prefix("gar/v").ok_or_else(wrong)?;
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let (number, types) = rest.split_at(digits);
        let version: u32 = number.parse().map_err(|_| wrong())?;
        let types = match types.trim() {
            "" => "",
            types => types
                .strip_prefix('(')
                .and_then(|t| t.strip_suffix(')'))
                .ok_or_else(wrong)?,
        };
        if version != 1 {
            return Err(wrong());
        }
        let types = types.split(',').map(str::trim).filter(|t| !t.is_empty());
        Ok(Self {
            version,
            user_types: types.map(String::from).collect(),
        })
    }

    /// The same version with the types `names` of the user.
    pub fn with_user_types<N: Into<String>>(mut self, names: impl IntoIterator<Item = N>) -> Self {
        self.user_types = names.into_iter().map(Into::into).collect();
        self
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn user_types(&self) -> &[String] {
        &self.user_types
    }

    /// Whether `name` is a type of this version, or one of the user's.
    pub fn has_type(&self, name: &str) -> bool {
        DataType::parse(name).is_some() || self.user_types.iter().any(|t| t == name)
    }
}

impl fmt::Display for InfoVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gar/v{}", self.version)?;
        if !self.user_types.is_empty() {
            write!(f, " ({})", self.user_types.join(","))?;
        }
        Ok(())
    }
}

/// Read the version of an info file, which stays the text it is. One that this crate does not know
/// is an error: the files of the graph can then be laid out in another way.
pub(crate) fn known<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    let text = String::deserialize(d)?;
    InfoVersion::parse(&text).map_err(serde::de::Error::custom)?;
    Ok(text)
}

/// What is wrong when a property has a type that is neither of the format nor named by
/// `version`.
pub(crate) fn unknown_type(version: &str, groups: &[PropertyGroup]) -> Option<String> {
    let named = InfoVersion::parse(version).unwrap_or_default();
    for property in groups.iter().flat_map(|g| &g.properties) {
        let mut ty = &property.data_type;
        if let DataType::List(item) = ty {
            ty = item;
        }
        if let DataType::UserDefined(name) = ty
            && !named.has_type(name)
        {
            return Some(format!(
                "unknown data type `{name}`: the version `{version}` does not name it"
            ));
        }
    }
    None
}
