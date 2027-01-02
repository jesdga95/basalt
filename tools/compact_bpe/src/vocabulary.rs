//! Store decoded bytes once. The spelling index, BPE and detokenizer refer to the same ranges.
use super::{CHAR_COUNT, MASK, MAX_RULES, memory_error};
use pyo3::{
    exceptions::{PyIndexError, PyOverflowError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use serde::de::{Deserializer, Error, MapAccess, Visitor};
use std::hash::{BuildHasher, RandomState};
use std::mem::size_of;

const MAX_LEN: usize = 256;
const SPECIAL: u32 = 1 << 31;

// Keep oversized Python integers in the same error path as any other
// out-of-range token ID. The HTTP handler maps IndexError to a 400.
fn id_error(py: Python<'_>, error: PyErr) -> PyErr {
    if error.is_instance_of::<PyOverflowError>(py) {
        PyIndexError::new_err("token id outside vocabulary")
    } else {
        error
    }
}

#[pyclass(frozen, module = "_basalt_compact_bpe")]
pub(crate) struct Vocabulary {
    data: Vec<u8>,
    ranges: Vec<(u32, u32)>,
    slots: Vec<u32>,
    alphabet: [char; 256],
    reverse: [u16; CHAR_COUNT],
    hasher: RandomState,
    longest: usize,
}

impl Vocabulary {
    fn bytes(&self, id: u32) -> &[u8] {
        let (start, end) = self.ranges[id as usize];
        &self.data[start as usize..(end & !SPECIAL) as usize]
    }
    pub(super) fn concatenate(&self, ids: impl ExactSizeIterator<Item = i64>) -> PyResult<Vec<u8>> {
        let mut out = Vec::new();
        out.try_reserve(ids.len()).map_err(|_| memory_error())?;
        for id in ids {
            let s = self.checked(id)?;
            out.try_reserve(s.len()).map_err(|_| memory_error())?;
            out.extend_from_slice(s);
        }
        Ok(out)
    }
    fn checked(&self, id: i64) -> PyResult<&[u8]> {
        if id < 0 || id as usize >= self.ranges.len() {
            return Err(PyIndexError::new_err("token id outside vocabulary"));
        }
        Ok(self.bytes(id as u32))
    }
    fn position(&self, raw: &[u8]) -> (usize, u32) {
        let hash = self.hasher.hash_one(raw);
        let tag = ((hash >> 32) as u32) & !MASK;
        let mut i = ((hash as u32 as u64 * self.slots.len() as u64) >> 32) as usize;
        loop {
            let item = self.slots[i];
            if item == MASK || (item & !MASK == tag && self.bytes(item & MASK) == raw) {
                return (i, tag);
            }
            i += 1;
            if i == self.slots.len() {
                i = 0
            }
        }
    }
    pub(super) fn ordinary(&self, raw: &[u8]) -> Option<u32> {
        if raw.len() > self.longest {
            return None;
        }
        let id = self.slots[self.position(raw).0] & MASK;
        (id != MASK && self.ranges[id as usize].1 & SPECIAL == 0).then_some(id)
    }
    fn convert<'a>(&self, s: &str, buf: &'a mut [u8; MAX_LEN]) -> Option<&'a [u8]> {
        let mut n = 0;
        for c in s.chars() {
            *buf.get_mut(n)? = u8::try_from(*self.reverse.get(c as usize)?).ok()?;
            n += 1;
        }
        Some(&buf[..n])
    }
    pub(super) fn count(&self) -> usize {
        self.ranges.len()
    }
}

struct Entries<'a>(&'a mut Vocabulary, &'a [u8]);
impl<'de> Visitor<'de> for Entries<'_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("token to id mapping")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let v = self.0;
        let mut n = 0;
        let mut buf = [0; MAX_LEN];
        while let Some((key, index)) = map.next_entry::<String, u32>()? {
            let i = index as usize;
            if i >= v.count() || v.ranges[i].0 != u32::MAX {
                return Err(A::Error::custom("invalid or duplicate token id"));
            }
            let raw = v
                .convert(&key, &mut buf)
                .ok_or_else(|| A::Error::custom("unsupported spelling"))?;
            let (pos, tag) = v.position(raw);
            if v.slots[pos] != MASK {
                return Err(A::Error::custom("duplicate token"));
            }
            v.slots[pos] = index | tag;
            v.longest = v.longest.max(raw.len());
            let start = v.data.len() as u32;
            v.data.try_reserve(raw.len()).map_err(A::Error::custom)?;
            v.data.extend_from_slice(raw);
            let flag = if matches!(self.1[i], 3 | 4) {
                SPECIAL
            } else {
                0
            };
            v.ranges[i] = (start, v.data.len() as u32 | flag);
            n += 1;
        }
        if n != v.count() {
            return Err(A::Error::custom("missing token"));
        }
        Ok(())
    }
}

#[pymethods]
impl Vocabulary {
    #[new]
    fn new(py: Python<'_>, raw: &[u8], types: &[u8], alphabet: &str) -> PyResult<Self> {
        let count = types.len();
        if count == 0 || count > MAX_RULES || count > raw.len() {
            return Err(PyValueError::new_err("unsupported vocabulary size"));
        }
        let alphabet: [char; 256] = alphabet
            .chars()
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| PyValueError::new_err("invalid alphabet"))?;
        let mut reverse = [u16::MAX; CHAR_COUNT];
        for (i, c) in alphabet.iter().enumerate() {
            if *c as usize >= CHAR_COUNT || reverse[*c as usize] != u16::MAX {
                return Err(PyValueError::new_err("invalid byte alphabet"));
            }
            reverse[*c as usize] = i as u16;
        }
        let mut v = Self {
            data: Vec::new(),
            ranges: vec![(u32::MAX, 0); count],
            slots: vec![MASK; count + count / 2 + 1],
            alphabet,
            reverse,
            hasher: RandomState::new(),
            longest: 0,
        };
        v.data
            .try_reserve_exact(count * 8)
            .map_err(|_| memory_error())?;
        py.detach(|| {
            let mut parser = serde_json::Deserializer::from_slice(raw);
            parser.deserialize_map(Entries(&mut v, types))?;
            parser.end()
        })
        .map_err(|_| PyValueError::new_err("unsupported vocabulary"))?;
        Ok(v)
    }
    fn __len__(&self) -> usize {
        self.count()
    }
    #[getter]
    fn longest(&self) -> usize {
        self.longest
    }
    #[getter]
    fn nbytes(&self) -> usize {
        size_of::<Self>()
            + self.data.capacity()
            + self.ranges.capacity() * 8
            + self.slots.capacity() * 4
    }
    pub(super) fn lookup(&self, s: &str) -> Option<u32> {
        let mut buf = [0; MAX_LEN];
        let raw = self.convert(s, &mut buf)?;
        let id = self.slots[self.position(raw).0] & MASK;
        (id != MASK).then_some(id)
    }
    fn spelling(&self, id: i64) -> PyResult<String> {
        Ok(self
            .checked(id)?
            .iter()
            .map(|b| self.alphabet[*b as usize])
            .collect())
    }
    fn token_bytes<'py>(
        &self,
        py: Python<'py>,
        id: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let id = id.extract::<i64>().map_err(|e| id_error(py, e))?;
        Ok(PyBytes::new(py, self.checked(id)?))
    }
    fn join<'py>(&self, py: Python<'py>, ids: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        let ids = ids.extract::<Vec<i64>>().map_err(|e| id_error(py, e))?;
        let out = self.concatenate(ids.into_iter())?;
        Ok(PyBytes::new(py, &out))
    }
}
