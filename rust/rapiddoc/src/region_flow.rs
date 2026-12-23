//! PDF region decisions. Executors own crops, inference and batching.
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Table,
    Formula,
    Seal,
}

impl Region {
    #[cfg(target_arch = "wasm32")]
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "table" => Some(Self::Table),
            "inline_formula" | "display_formula" => Some(Self::Formula),
            "seal" => Some(Self::Seal),
            _ => None,
        }
    }

    pub fn detection(det: &Value) -> Option<Self> {
        match det["category_id"].as_i64() {
            Some(5) => Some(Self::Table),
            Some(8 | 13 | 14) => Some(Self::Formula),
            _ if det["original_label"] == "seal" => Some(Self::Seal),
            _ => None,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn key(self) -> &'static str {
        match self {
            Self::Table => "table",
            Self::Formula => "formula",
            Self::Seal => "seal",
        }
    }
}

/// A native table is final only when the rule accepted usable HTML.
pub fn accepted_table(result: &Value) -> bool {
    result["accepted"] == true
        && result["table"]["html"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
}

#[derive(Debug, PartialEq, Eq)]
pub enum TableAction {
    Keep,
    Backup,
    Text,
}

/// A rejected secondary candidate falls through to the same terminal decision.
/// Only the executor knows whether a distinct backup is available.
pub fn table_action(
    rejected: bool,
    loss: bool,
    suspicious: bool,
    backup: bool,
    text: bool,
) -> TableAction {
    if backup && (rejected || loss || suspicious) {
        TableAction::Backup
    } else if text && loss {
        TableAction::Text
    } else {
        TableAction::Keep
    }
}

#[cfg(not(target_arch = "wasm32"))]
use rapiddoc_inference::formula::has_repetitive_output as repetitive;
#[cfg(target_arch = "wasm32")]
#[path = "../../rapiddoc-inference/src/formula/repetition.rs"]
mod repetition;
#[cfg(target_arch = "wasm32")]
use repetition::repetitive;

pub fn retry_inline(latex: &str) -> bool {
    !latex.contains(r"\begin") && repetitive(latex)
}

pub fn usable_retry(latex: &str) -> bool {
    !latex.trim().is_empty() && !repetitive(latex)
}

pub fn seal_line(score: f64) -> bool {
    score >= 0.5
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn native_table_requires_an_accepted_result() {
        assert!(!accepted_table(
            &json!({"accepted":true,"table":{"html":" "}})
        ));
        assert!(!accepted_table(
            &json!({"accepted":false,"table":{"html":"x"}})
        ));
        assert!(accepted_table(
            &json!({"accepted":true,"table":{"html":"<table/>"}})
        ));
    }

    #[test]
    fn retry_precedes_text_and_stops_after_the_last_candidate() {
        use TableAction::*;
        assert_eq!(table_action(false, false, false, true, true), Keep);
        assert_eq!(table_action(false, false, true, true, true), Backup);
        assert_eq!(table_action(true, false, false, true, false), Backup);
        assert_eq!(table_action(false, true, false, true, true), Backup);
        assert_eq!(table_action(false, true, false, false, true), Text);
        assert_eq!(table_action(false, true, false, false, false), Keep);
    }

    #[test]
    fn empty_or_repeating_retry_cannot_replace_a_formula() {
        let repeated = "x ".repeat(128);
        assert!(retry_inline(&repeated));
        assert!(!retry_inline(&format!(r"\begin{{matrix}}{repeated}")));
        assert!(!usable_retry(&repeated));
        assert!(!usable_retry(" "));
        assert!(usable_retry("x+1"));
        assert!(seal_line(0.5));
        assert!(!seal_line(0.4999));
    }
}
