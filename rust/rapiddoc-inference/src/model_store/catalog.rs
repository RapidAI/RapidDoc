//! Canonical, language-independent registry. Parser support is separate from
//! whether an artifact can be downloaded.
use super::{StoreError, StoreErrorKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const CATALOG_JSON: &str = include_str!("../../models.json");

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub filename: String,
    pub sha256: String,
    pub url: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema_version: u32,
    pub defaults: BTreeMap<String, String>,
    pub models: BTreeMap<String, Model>,
}

impl Catalog {
    /// Only for selecting graph rewrites. Downloads and cache identity always
    /// use the actual file digest, including for FP16-storage variants.
    pub fn graph_id(&self, sha: &str) -> Option<&str> {
        self.models.iter().find_map(|(id, m)| {
            (m.sha256.eq_ignore_ascii_case(sha) || is_compact_graph(id, sha)).then_some(id.as_str())
        })
    }

    pub fn from_json(json: &str) -> Result<Self, StoreError> {
        let catalog: Self = serde_json::from_str(json)
            .map_err(|e| StoreError::new(StoreErrorKind::InvalidInput, e.to_string()))?;
        if catalog.schema_version != 1 || catalog.models.is_empty() {
            return Err(StoreError::invalid("Unsupported/empty model catalog"));
        }
        for (id, model) in &catalog.models {
            if id.is_empty()
                || model.filename.is_empty()
                || matches!(model.filename.as_str(), "." | "..")
                || model.filename.contains(['/', '\\', ':'])
                || model.filename.chars().any(char::is_control)
                || model.sha256.len() != 64
                || !model.sha256.bytes().all(|c| c.is_ascii_hexdigit())
                || !(model.url.starts_with("https://") || model.url.starts_with("http://"))
            {
                return Err(StoreError::invalid(format!(
                    "Invalid model catalog entry: {id}"
                )));
            }
        }
        for (role, id) in &catalog.defaults {
            if !catalog.models.contains_key(id) {
                return Err(StoreError::invalid(format!(
                    "Unknown model {id} for role {role}"
                )));
            }
        }
        Ok(catalog)
    }

    pub fn bundled() -> Result<Self, StoreError> {
        Self::from_json(CATALOG_JSON)
    }

    pub fn model(&self, role_or_id: &str) -> Result<(&str, &Model), StoreError> {
        let id = self
            .defaults
            .get(role_or_id)
            .map(String::as_str)
            .unwrap_or(role_or_id);
        self.models
            .get_key_value(id)
            .map(|(id, model)| (id.as_str(), model))
            .ok_or_else(|| StoreError::invalid(format!("Unknown model ID or role: {role_or_id}")))
    }
}

fn is_compact_graph(id: &str, sha: &str) -> bool {
    let expected: &[&str] = match id {
        "pp_ocrv6_det_small" => &[
            "753e096ff3310b5fce6e19d49814b24fcbe18a7aaa1f9f18b6a6f653a5c5b692",
            "ee8b0a111a6431ec32d47628b5bafdc8dd434524c7ffb4f5f6c28f3d6fbe433b",
        ],
        "pp_formulanet_plus_m" => &[
            "f45696913d28320fcf00ecad9ba2a6b1ae4fd2395b82300d9e07d2060ca6a714",
            "f8b269364303217b2925ffee4d0b107cb2cfc620b98a2b6fdecb6eb1539f493a",
            "614b5eb7e13fce8ffc2f9c9f90f00d991488880fe00c208cd474f881daa8d190",
            "9fd7660618a823b826bae364ff0a749019b7098714751b3900ce330e348d3f37",
        ],
        "pp_doclayoutv4" => &[
            "33809f49d884041f2e539a57017e6f13e9a9a4ff8cf363bef7ac9876b4f98281",
            "63c6f92dc4e914086471078319f7c79e43d77abf8fe7a8fadc367656d3594f54",
        ],
        _ => return false,
    };
    expected.iter().any(|digest| sha.eq_ignore_ascii_case(digest))
}

#[test]
fn compact_weights_match_graphs_but_do_not_replace_catalog_checksums() {
    let catalog = Catalog::bundled().unwrap();
    for (id, digest) in [
        ("pp_ocrv6_det_small", "753e096ff3310b5fce6e19d49814b24fcbe18a7aaa1f9f18b6a6f653a5c5b692"),
        ("pp_ocrv6_det_small", "ee8b0a111a6431ec32d47628b5bafdc8dd434524c7ffb4f5f6c28f3d6fbe433b"),
        ("pp_formulanet_plus_m", "f45696913d28320fcf00ecad9ba2a6b1ae4fd2395b82300d9e07d2060ca6a714"),
        ("pp_formulanet_plus_m", "f8b269364303217b2925ffee4d0b107cb2cfc620b98a2b6fdecb6eb1539f493a"),
        ("pp_formulanet_plus_m", "9fd7660618a823b826bae364ff0a749019b7098714751b3900ce330e348d3f37"),
        ("pp_doclayoutv4", "63c6f92dc4e914086471078319f7c79e43d77abf8fe7a8fadc367656d3594f54"),
        ("pp_formulanet_plus_m", "614b5eb7e13fce8ffc2f9c9f90f00d991488880fe00c208cd474f881daa8d190"),
        ("pp_doclayoutv4", "33809f49d884041f2e539a57017e6f13e9a9a4ff8cf363bef7ac9876b4f98281"),
    ] {
        assert_eq!(catalog.graph_id(digest), Some(id));
        assert_ne!(catalog.models[id].sha256, digest);
    }
    assert_eq!(catalog.graph_id(&"0".repeat(64)), None);
}
