//! Numeric BPE for complete byte-level Qwen vocabularies. No Python references are
//! retained, so long pieces can be merged without holding the interpreter lock.
#![forbid(unsafe_code)]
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

#[derive(Clone, Copy)]
struct Rule {
    left: u32,
    right: u32,
    rank: u32,
    result: u32,
}

#[pyclass(frozen, module = "_basalt_compact_bpe")]
struct Table {
    rules: Vec<Rule>,
    slots: Vec<u32>,
    chars: [u32; CHAR_COUNT],
    alphabet: [char; 256],
    byte_ids: [u32; 256],
    longest: usize,
}

impl Table {
    fn locate(&self, left: u32, right: u32) -> usize {
        let mask = self.slots.len() - 1;
        let mut x = ((left as u64) << 32) | right as u64;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        let mut pos = ((x ^ (x >> 31)) as usize) & mask;
        loop {
            let at = self.slots[pos];
            if at == NONE {
                return pos;
            }
            let r = &self.rules[at as usize];
            if r.left == left && r.right == right {
                return pos;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn find(&self, l: u32, r: u32) -> Option<(u32, Rule)> {
        let i = self.slots[self.locate(l, r)];
        self.rules.get(i as usize).map(|rule| (i, *rule))
    }

    fn insert(&mut self, r: Rule) {
        let pos = self.locate(r.left, r.right);
        if self.slots[pos] == NONE {
            self.slots[pos] = self.rules.len() as u32;
            self.rules.push(r);
        } else {
            // The first insertion fixes the iteration order, the last sets the rank.
            self.rules[self.slots[pos] as usize].rank = r.rank;
        }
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
            let r = self.rules[idx as usize];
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
    fn new(ids: &Bound<'_, PyDict>, raw: &[u8], alphabet: &str, longest: usize) -> PyResult<Self> {
        // Parse the existing merges.txt bytes without building a Python list of lines.
        let text = std::str::from_utf8(raw)
            .map_err(|_| PyValueError::new_err("invalid merge encoding"))?;
        let count = text.split('\n').count();
        if count > MAX_RULES || ids.len() > MAX_RULES {
            return Err(PyValueError::new_err("unsupported table size"));
        }
        let mut chars = [NONE; CHAR_COUNT];
        let get = |s: &str| -> PyResult<u32> {
            let item = ids
                .get_item(s)?
                .ok_or_else(|| PyValueError::new_err("incomplete merge vocabulary"))?;
            let id = item.extract::<u32>()?;
            if id as usize >= ids.len() {
                return Err(PyValueError::new_err("invalid vocabulary id"));
            }
            Ok(id)
        };
        for (c, id) in chars.iter_mut().enumerate() {
            if let Some(ch) = char::from_u32(c as u32)
                && let Some(item) = ids.get_item(ch.to_string())?
            {
                *id = item.extract::<u32>()?;
                if *id as usize >= ids.len() {
                    return Err(PyValueError::new_err("invalid character id"));
                }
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
            slots: Vec::new(),
            chars,
        };
        let capacity = (count + count / 3 + 1).max(16).next_power_of_two();
        table
            .slots
            .try_reserve_exact(capacity)
            .map_err(|_| memory_error())?;
        table.slots.resize(capacity, NONE);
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
            });
        }
        Ok(table)
    }
    fn __len__(&self) -> usize {
        self.rules.len()
    }
    #[getter]
    fn nbytes(&self) -> usize {
        size_of::<Self>()
            + self.rules.capacity() * size_of::<Rule>()
            + self.slots.capacity() * size_of::<u32>()
    }
    fn item(&self, i: usize) -> PyResult<(u32, u32, u32)> {
        let r = self
            .rules
            .get(i)
            .ok_or_else(|| PyIndexError::new_err("merge index"))?;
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
    m.add_function(wrap_pyfunction!(split::unicode_plane, m)?)?;
    m.add_class::<split::QwenSplitter>()?;
    m.add_class::<Table>()
}
