//! Only the flat token-ID API. Unsupported JSON keeps the server's ordinary
//! decoder, including its error messages, duplicate-key policy and depth limit.
use super::{memory_error, vocabulary::Vocabulary};
use pyo3::{prelude::*, types::PyBytes};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    model: Option<String>,
    tokens: Vec<u32>,
}

#[pyclass(frozen, module = "_basalt_compact_bpe")]
pub(crate) struct TokenBatch(Vec<u32>);

#[pymethods]
impl TokenBatch {
    fn as_list(&self) -> &[u32] {
        &self.0
    }

    fn join<'py>(&self, py: Python<'py>, vocab: &Vocabulary) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| vocab.concatenate(self.0.iter().copied().map(i64::from)))?;
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pyfunction]
pub(crate) fn parse_token_body(
    py: Python<'_>,
    body: &[u8],
) -> Option<(Option<String>, TokenBatch)> {
    py.detach(|| {
        // Serde also accepts arrays for structs. The HTTP API requires an object.
        if body.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
            return None;
        }
        let input: Input = serde_json::from_slice(body).ok()?;
        Some((input.model, TokenBatch(input.tokens)))
    })
}

#[pyfunction]
pub(crate) fn token_reply(py: Python<'_>, ids: Vec<u32>) -> PyResult<String> {
    py.detach(|| {
        // The same spacing as json.dumps. Reserve the upper bound before writing.
        let mut text = String::new();
        text.try_reserve_exact(ids.len().saturating_mul(12).saturating_add(14))
            .map_err(|_| memory_error())?;
        text.push_str("{\"tokens\": [");
        let mut decimal = itoa::Buffer::new();
        for (i, id) in ids.into_iter().enumerate() {
            if i > 0 {
                text.push_str(", ")
            }
            text.push_str(decimal.format(id));
        }
        text.push_str("]}");
        Ok(text)
    })
}
