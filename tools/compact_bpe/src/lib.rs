//! Numeric BPE for complete byte-level Qwen vocabularies. No Python references are
//! retained, so long pieces can be merged without holding the interpreter lock.
#![forbid(unsafe_code)]
mod metadata;
mod token_json;
mod vocabulary;
use vocabulary::Vocabulary;
mod runs;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::mem::size_of;

const NONE: u32 = u32::MAX;
const RELEASE_AT: usize = 4096;
const MAX_RULES: usize = 4_000_000;
const CHAR_COUNT: usize = 384;
// Two symbol IDs take 44 bits, leaving 20 for the result. An exceptional table stores
// the two high result bits beside its explicit ranks. Ordinarily the row index is the rank.
const BITS: u32 = 22;
const MASK: u32 = (1 << BITS) - 1;
const PAIR_MASK: u64 = (1u64 << (2 * BITS)) - 1;
const BYTE_PAIRS: usize = 256 * 256;
const RESULT_BITS: u32 = 64 - 2 * BITS;
const _: () = assert!(MAX_RULES <= MASK as usize);

fn key(left: u32, right: u32) -> u64 {
    ((left as u64) << BITS) | right as u64
}

#[derive(Clone, Copy)]
struct Rule {
    left: u32,
    right: u32,
    rank: u32,
    result: u32,
}

#[pyclass(frozen, module = "_basalt_compact_bpe")]
struct Table {
    rules: Vec<u64>,
    extra: Option<Vec<u32>>,
    slots: Vec<u32>,
    byte_pairs: Vec<u32>,
    chars: [u32; CHAR_COUNT],
    alphabet: [char; 256],
    byte_ids: [u32; 256],
    longest: usize,
}

impl Table {
    #[inline]
    fn locate(&self, left: u32, right: u32) -> (usize, u32) {
        let mut x = ((left as u64) << 32) | right as u64;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        // Reduce the low hash word into the exact slot count. A ten-bit tag avoids
        // reading a random row on most misses. A hit still compares both symbol IDs.
        let count = self.slots.len();
        let mut pos = ((x as u32 as u64 * count as u64) >> 32) as usize;
        let tag = ((x >> 32) as u32) & !MASK;
        let target = key(left, right);
        loop {
            let at = self.slots[pos];
            let id = at & MASK;
            if id == MASK || (at & !MASK == tag && self.rules[id as usize] & PAIR_MASK == target) {
                return (pos, tag);
            }
            pos += 1;
            if pos == count {
                pos = 0;
            }
        }
    }

    #[inline]
    fn row(&self, i: u32) -> Rule {
        let row = self.rules[i as usize];
        let r = self.extra.as_ref().map_or(i, |v| v[i as usize]);
        Rule {
            left: (row >> BITS) as u32 & MASK,
            right: row as u32 & MASK,
            rank: r & MASK,
            result: (row >> (2 * BITS)) as u32 | ((r >> BITS) << RESULT_BITS),
        }
    }

    #[inline]
    fn find(&self, l: u32, r: u32) -> Option<(u32, Rule)> {
        if l > MASK || r > MASK {
            return None;
        }

        let i = if (l | r) < 256 && !self.byte_pairs.is_empty() {
            self.byte_pairs[((l << 8) | r) as usize]
        } else {
            self.slots[self.locate(l, r).0] & MASK
        };
        (i != MASK).then(|| (i, self.row(i)))
    }

    fn insert(&mut self, r: Rule) -> PyResult<()> {
        let (pos, tag) = self.locate(r.left, r.right);
        let id = self.slots[pos] & MASK;
        // A duplicate fixes the last rank at an existing index. All subsequent
        // new rows then have explicit ranks too. Earlier rows still have rank i.
        if self.extra.is_none() && (id != MASK || r.result >= (1 << RESULT_BITS)) {
            let mut ranks = Vec::new();
            ranks
                .try_reserve_exact(self.rules.capacity())
                .map_err(|_| memory_error())?;
            ranks.extend(0..self.rules.len() as u32);
            self.extra = Some(ranks);
        }
        let meta = r.rank | ((r.result >> RESULT_BITS) << BITS);
        if id == MASK {
            self.slots[pos] = self.rules.len() as u32 | tag;
            self.rules
                .push(key(r.left, r.right) | ((r.result as u64) << (2 * BITS)));
            if let Some(extra) = &mut self.extra {
                extra.push(meta);
            }
        } else if let Some(extra) = &mut self.extra {
            extra[id as usize] = meta;
        }
        Ok(())
    }

    fn merge(&self, text: &str, threshold: usize) -> Result<Option<Vec<u32>>, ()> {
        if text.len() >= u32::MAX as usize {
            return Ok(None);
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(text.len()).map_err(|_| ())?;
        for c in text.chars() {
            let id = self.chars.get(c as usize).copied().unwrap_or(NONE);
            if id == NONE {
                return Ok(None);
            }
            ids.push(id);
        }
        self.reduce(&mut ids, threshold)?;
        Ok(Some(ids))
    }

    fn merge_bytes(&self, raw: &[u8]) -> Result<Vec<u32>, ()> {
        let mut ids = Vec::new();
        ids.try_reserve_exact(raw.len()).map_err(|_| ())?;
        ids.extend(raw.iter().map(|b| self.byte_ids[*b as usize]));
        self.reduce(&mut ids, 64)?;
        Ok(ids)
    }

    fn reduce(&self, ids: &mut Vec<u32>, threshold: usize) -> Result<(), ()> {
        if ids.len() > threshold.min(64) {
            return self.heap(ids);
        }
        if ids.len() < 2 {
            return Ok(());
        }
        // Cache adjacent rules. A merge changes only its two incident edges.
        // Equal ranks are resolved by the first position in the remaining slice.
        let edge = |a, b| {
            self.find(a, b)
                .map_or((NONE, NONE), |(_, r)| (r.rank, r.result))
        };
        let mut edges = [(NONE, NONE); 64];
        for (i, p) in ids.windows(2).enumerate() {
            edges[i] = edge(p[0], p[1]);
        }
        while ids.len() > 1 {
            let count = ids.len() - 1;
            let mut best = 0;
            for j in 1..count {
                if edges[j].0 < edges[best].0 {
                    best = j;
                }
            }
            let (rank, result) = edges[best];
            if rank == NONE {
                break;
            }
            ids[best] = result;
            ids.remove(best + 1);
            if best > 0 {
                edges[best - 1] = edge(ids[best - 1], result);
            }
            if best + 1 < ids.len() {
                edges.copy_within(best + 2..count, best + 1);
                edges[best] = edge(result, ids[best + 1]);
            }
        }
        Ok(())
    }

    fn heap(&self, ids: &mut Vec<u32>) -> Result<(), ()> {
        let n = ids.len() as u32;
        let mut next = Vec::new();
        let mut prev = Vec::new();
        let mut pairs = BinaryHeap::new();
        next.try_reserve_exact(n as usize).map_err(|_| ())?;
        prev.try_reserve_exact(n as usize).map_err(|_| ())?;
        // A sparse word may have very few valid pairs. Grow on demand instead of
        // allocating space for two heap entries per symbol up front.
        pairs
            .try_reserve_exact((n as usize).min(RELEASE_AT))
            .map_err(|_| ())?;
        for i in 0..n {
            next.push(i + 1);
            prev.push(i.wrapping_sub(1));
            if i + 1 < n
                && let Some((idx, r)) = self.find(ids[i as usize], ids[(i + 1) as usize])
            {
                pairs.try_reserve(1).map_err(|_| ())?;
                pairs.push(Reverse((r.rank, i, idx)));
            }
        }
        while let Some(Reverse((_, i, idx))) = pairs.pop() {
            let r = self.row(idx);
            let j = next[i as usize];
            if ids[i as usize] != r.left || j >= n || ids[j as usize] != r.right {
                continue;
            }
            let h = prev[i as usize];
            let k = next[j as usize];
            ids[i as usize] = r.result;
            ids[j as usize] = NONE;
            next[i as usize] = k;
            if k < n {
                prev[k as usize] = i;
            }
            for (a, b) in [(h, i), (i, k)] {
                if a < n
                    && b < n
                    && let Some((id, v)) = self.find(ids[a as usize], ids[b as usize])
                {
                    pairs.try_reserve(1).map_err(|_| ())?;
                    pairs.push(Reverse((v.rank, a, id)));
                }
            }
        }
        ids.retain(|i| *i != NONE);
        Ok(())
    }
}

fn memory_error() -> PyErr {
    PyMemoryError::new_err("unable to allocate numeric merge table or word")
}
#[pymethods]
impl Table {
    #[new]
    fn new(ids: &Bound<'_, PyAny>, raw: &[u8], alphabet: &str, longest: usize) -> PyResult<Self> {
        // Parse the existing merges.txt bytes without building a Python list of lines.
        let text = std::str::from_utf8(raw)
            .map_err(|_| PyValueError::new_err("invalid merge encoding"))?;
        let count = text.split('\n').count();
        let packed = ids.cast::<Vocabulary>().ok().map(|v| v.get());
        let index = if packed.is_some() {
            None
        } else {
            Some(ids.cast::<PyDict>()?)
        };
        let size = ids.len()?;
        if count > MAX_RULES || size > MAX_RULES {
            return Err(PyValueError::new_err("unsupported table size"));
        }
        let lookup = |s: &str| -> PyResult<Option<u32>> {
            let result = if let Some(v) = packed {
                v.lookup(s)
            } else if let Some(index) = index {
                index.get_item(s)?.map(|x| x.extract::<u32>()).transpose()?
            } else {
                None
            };
            if result.is_some_and(|id| id as usize >= size) {
                return Err(PyValueError::new_err("invalid vocabulary id"));
            }
            Ok(result)
        };
        let get = |s: &str| -> PyResult<u32> {
            lookup(s)?.ok_or_else(|| PyValueError::new_err("incomplete merge vocabulary"))
        };
        let mut chars = [NONE; CHAR_COUNT];
        for (c, id) in chars.iter_mut().enumerate() {
            if let Some(ch) = char::from_u32(c as u32)
                && let Some(i) = lookup(&ch.to_string())?
            {
                *id = i
            }
        }
        let alphabet: [char; 256] = alphabet
            .chars()
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| PyValueError::new_err("invalid byte alphabet"))?;
        let byte_ids = alphabet.map(|c| chars.get(c as usize).copied().unwrap_or(NONE));
        let mut table = Self {
            alphabet,
            byte_ids,
            longest,
            rules: Vec::new(),
            extra: None,
            byte_pairs: Vec::new(),
            slots: Vec::new(),
            chars,
        };
        // Keep the load below two thirds with room for an empty sentinel.
        let capacity = (count + count / 2 + 1).max(16);
        table
            .slots
            .try_reserve_exact(capacity)
            .map_err(|_| memory_error())?;
        table.slots.resize(capacity, MASK);
        table
            .rules
            .try_reserve_exact(count)
            .map_err(|_| memory_error())?;
        let mut joined = String::new();
        for (rank, line) in text.split('\n').enumerate() {
            // Only a CR immediately before LF is a line ending. A final LF still creates an empty rule.
            let pair = if rank + 1 < count {
                line.strip_suffix('\r').unwrap_or(line)
            } else {
                line
            };
            let (l, r) = pair
                .split_once(' ')
                .filter(|(_, r)| !r.contains(' '))
                .ok_or_else(|| PyValueError::new_err("invalid merge pair"))?;
            joined.clear();
            joined.try_reserve(pair.len()).map_err(|_| memory_error())?;
            joined.push_str(l);
            joined.push_str(r);
            table.insert(Rule {
                left: get(l)?,
                right: get(r)?,
                result: get(&joined)?,
                rank: rank as u32,
            })?;
        }
        // Initial byte pairs dominate the first reduction pass. Keep this index
        // only for large tables; its entries are row indices, never token IDs.
        if table.rules.len() >= BYTE_PAIRS {
            table
                .byte_pairs
                .try_reserve_exact(BYTE_PAIRS)
                .map_err(|_| memory_error())?;
            table.byte_pairs.resize(BYTE_PAIRS, MASK);
            for i in 0..table.rules.len() {
                let r = table.row(i as u32);
                if (r.left | r.right) < 256 {
                    table.byte_pairs[((r.left << 8) | r.right) as usize] = i as u32;
                }
            }
        }
        Ok(table)
    }
    fn __len__(&self) -> usize {
        self.rules.len()
    }
    #[getter]
    fn nbytes(&self) -> usize {
        size_of::<Self>()
            + self.rules.capacity() * size_of::<u64>()
            + self.byte_pairs.capacity() * size_of::<u32>()
            + self.extra.as_ref().map_or(0, Vec::capacity) * size_of::<u32>()
            + self.slots.capacity() * size_of::<u32>()
    }
    fn item(&self, i: usize) -> PyResult<(u32, u32, u32)> {
        if i >= self.rules.len() {
            return Err(PyIndexError::new_err("merge index"));
        }
        let r = self.row(i as u32);
        Ok((r.left, r.right, r.rank))
    }
    fn rank(&self, left: u32, right: u32) -> Option<u32> {
        self.find(left, right).map(|(_, r)| r.rank)
    }
    fn run_plan(&self, py: Python<'_>, text: &str) -> Option<(Vec<String>, Vec<u32>, String)> {
        if text.len() >= RELEASE_AT {
            py.detach(|| runs::plan(text))
        } else {
            runs::plan(text)
        }
    }
    #[getter]
    fn complete(&self) -> bool {
        !self.byte_ids.contains(&NONE)
    }

    fn packed_piece<'py>(
        &self,
        py: Python<'py>,
        vocab: &Vocabulary,
        canonical: &Bound<'py, PyList>,
        raw: &[u8],
    ) -> PyResult<Bound<'py, PyList>> {
        if raw.len() >= u32::MAX as usize {
            return Err(PyValueError::new_err("piece too long"));
        }
        // The bounded piece cache can retain millions of references. Materialize
        // a Python integer only when an ID first occurs, then share it.
        let out = PyList::empty(py);
        let push = |id: u32| -> PyResult<()> {
            let item = canonical.get_item(id as usize)?;
            if item.is_none() {
                let new_id = id.into_pyobject(py)?;
                canonical.set_item(id as usize, &new_id)?;
                out.append(new_id)
            } else {
                out.append(item)
            }
        };
        if let Some(id) = vocab.ordinary(raw) {
            push(id)?;
            return Ok(out);
        }
        let work = || self.merge_bytes(raw);
        let tokens = if raw.len() >= RELEASE_AT {
            py.detach(work)
        } else {
            work()
        }
        .map_err(|_| memory_error())?;
        for id in tokens {
            push(id)?;
        }
        Ok(out)
    }
    fn piece<'py>(
        &self,
        py: Python<'py>,
        ids: &Bound<'py, PyDict>,
        specials: &Bound<'py, PyDict>,
        canonical: &Bound<'py, PyTuple>,
        raw: &[u8],
    ) -> PyResult<Bound<'py, PyList>> {
        if raw.len() >= u32::MAX as usize {
            return Err(PyValueError::new_err("piece too long"));
        }
        let out = PyList::empty(py);
        // Qwen4 prefers an ordinary whole-piece token even if rules could split it.
        if raw.len() <= self.longest {
            let spelling: String = raw.iter().map(|b| self.alphabet[*b as usize]).collect();
            if let Some(id) = ids.get_item(&spelling)?
                && !specials.contains(&spelling)?
            {
                out.append(id)?;
                return Ok(out);
            }
        }
        let work = || self.merge_bytes(raw);
        let tokens = if raw.len() >= RELEASE_AT {
            py.detach(work)
        } else {
            work()
        }
        .map_err(|_| memory_error())?;
        for id in tokens {
            out.append(canonical.get_item(id as usize)?)?;
        }
        Ok(out)
    }

    fn encode(&self, py: Python<'_>, text: &str, threshold: usize) -> PyResult<Option<Vec<u32>>> {
        let work = || self.merge(text, threshold);
        let out = if text.len() >= RELEASE_AT {
            py.detach(work)
        } else {
            work()
        };
        out.map_err(|_| memory_error())
    }
}
mod split;
#[pymodule]
fn _basalt_compact_bpe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 4)?;
    m.add_function(wrap_pyfunction!(metadata::serving_meta, m)?)?;
    m.add_function(wrap_pyfunction!(split::unicode_plane, m)?)?;
    m.add_class::<split::QwenSplitter>()?;
    m.add_function(wrap_pyfunction!(token_json::parse_token_body, m)?)?;
    m.add_function(wrap_pyfunction!(token_json::token_reply, m)?)?;
    m.add_class::<token_json::TokenBatch>()?;
    m.add_class::<Vocabulary>()?;
    m.add_class::<Table>()
}
