//! Serve reads the exact tokenizer sections from the pack. Exclude only the
//! parallel GGUF arrays when loading settings for that model.
use pyo3::prelude::*;
use serde_json::value::RawValue;
use std::collections::BTreeMap;

const SKIP: [&str; 3] = [
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
];

type Fields<'a> = BTreeMap<String, &'a RawValue>;

struct Metadata;
impl<'de> serde::de::Visitor<'de> for Metadata {
    type Value = (Fields<'de>, Fields<'de>);

    fn expecting(&self, out: &mut std::fmt::Formatter) -> std::fmt::Result {
        out.write_str("model metadata object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut root = Fields::new();
        let mut kv = Fields::new();
        while let Some(k) = map.next_key::<String>()? {
            if k == "gguf_kv" {
                kv = map.next_value()?;
            } else {
                root.insert(k, map.next_value()?);
            }
        }
        Ok((root, kv))
    }
}

fn select(raw: &[u8]) -> Option<String> {
    use serde::de::Deserializer;
    let source = std::str::from_utf8(raw).ok()?;
    let mut parser = serde_json::Deserializer::from_str(source);
    let (mut root, mut kv) = parser.deserialize_map(Metadata).ok()?;
    parser.end().ok()?;
    if kv.get("general.architecture")?.get() != r#""qwen4exp""#
        || kv.get("tokenizer.ggml.pre")?.get() != r#""qwen4""#
        || !SKIP
            .iter()
            .all(|k| kv.get(*k).is_some_and(|v| v.get().starts_with('[')))
    {
        return None;
    }
    for k in SKIP {
        kv.remove(k);
    }
    // RawValue keeps the spelling of numbers, and leaves final parsing to Python.
    let selected = RawValue::from_string(serde_json::to_string(&kv).ok()?).ok()?;
    root.insert("gguf_kv".into(), &selected);
    serde_json::to_string(&root).ok()
}

#[pyfunction]
pub fn serving_meta(py: Python<'_>, raw: &[u8]) -> Option<String> {
    py.detach(|| select(raw))
}
