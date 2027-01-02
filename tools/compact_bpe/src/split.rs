//! QWEN35_PATTERN over the installed regex library’s Unicode character classes.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::str::Chars;

const INDEX: usize = 0x1100;
const WORD: u8 = 1;
const NUMBER: u8 = 2;
const SPACE: u8 = 3;

#[pyfunction]
pub fn unicode_plane(plane: u32) -> PyResult<String> {
    if plane >= 17 {
        return Err(PyValueError::new_err("invalid plane"));
    }
    Ok((plane * 65536..(plane + 1) * 65536)
        .map(|i| char::from_u32(i).unwrap_or('\0'))
        .collect())
}

#[inline]
fn kind(c: char, classes: &[u8]) -> u8 {
    let n = c as usize;
    classes[INDEX + 256 * classes[n >> 8] as usize + (n & 255)]
}

#[inline]
fn newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

#[inline]
fn contraction(cs: &mut Chars<'_>) -> bool {
    let mut look = cs.clone();
    if let Some(head) = look.next() {
        let yes = match head.to_ascii_lowercase() {
            's' | 't' | 'd' | 'm' => true,
            'r' | 'v' => matches!(look.next(), Some('e' | 'E')),
            'l' => matches!(look.next(), Some('l' | 'L')),
            _ => false,
        };
        if yes {
            *cs = look;
            return true;
        }
    }
    false
}

#[inline]
fn advance(cur: char, cs: &mut Chars<'_>, classes: &[u8]) {
    if cur == '\'' && contraction(cs) {
        return;
    }
    let ty = kind(cur, classes);
    if ty == NUMBER {
        return;
    }
    // A non-number outside CR/LF may prefix a run of letters and marks.
    // A leading mark is always part of that run, even as a single character.
    if ty == WORD || (!newline(cur) && cs.clone().next().is_some_and(|c| kind(c, classes) == WORD))
    {
        while cs.clone().next().is_some_and(|c| kind(c, classes) == WORD) {
            cs.next();
        }
        return;
    }
    // A punctuation run may take one leading ASCII space and any trailing CR/LF.
    if ty != SPACE || (cur == ' ' && cs.clone().next().is_some_and(|c| kind(c, classes) == 0)) {
        while cs.clone().next().is_some_and(|c| kind(c, classes) == 0) {
            cs.next();
        }
        while cs.clone().next().is_some_and(newline) {
            cs.next();
        }
        return;
    }
    // Consume whitespace through the last newline, otherwise leave one
    // character before a non-space when the run has at least two.
    let mut after_nl = newline(cur).then(|| cs.clone());
    let mut before_last = None;
    while let Some(c) = cs.clone().next() {
        if kind(c, classes) != SPACE {
            break;
        }
        before_last = Some(cs.clone());
        cs.next();
        if newline(c) {
            after_nl = Some(cs.clone());
        }
    }
    if let Some(saved) = after_nl {
        *cs = saved;
    } else if !cs.as_str().is_empty()
        && let Some(saved) = before_last
    {
        *cs = saved;
    }
}

#[pyclass(frozen)]
pub struct QwenSplitter {
    classes: Vec<u8>,
}

#[pymethods]
impl QwenSplitter {
    #[new]
    fn new(classes: &[u8]) -> PyResult<Self> {
        if classes.len() < INDEX + 256
            || classes.len() > INDEX + 65536
            || classes[..INDEX]
                .iter()
                .any(|&v| (v as usize + 1) * 256 > classes.len() - INDEX)
            || classes[INDEX..].iter().any(|&c| c > SPACE)
        {
            return Err(PyValueError::new_err("invalid classification table"));
        }
        Ok(Self {
            classes: classes.to_vec(),
        })
    }

    fn __call__<'py>(&self, py: Python<'py>, raw: &[u8]) -> PyResult<Bound<'py, PyList>> {
        let text = std::str::from_utf8(raw).map_err(|_| PyValueError::new_err("invalid UTF-8"))?;
        let out = PyList::empty(py);
        let mut cs = text.chars();
        let mut tail = text;
        if raw.len() < 16384 {
            while let Some(c) = cs.next() {
                advance(c, &mut cs, &self.classes);
                let rest = cs.as_str();
                out.append(&tail[..tail.len() - rest.len()])?;
                tail = rest;
            }
        } else {
            // Do the expensive scan outside the interpreter. Bound temporary storage
            // independently of the prompt length, even for one-character pieces.
            let mut offsets = [0usize; 1024];
            while !cs.as_str().is_empty() {
                let count = py.detach(|| {
                    let mut n = 0;
                    for off in &mut offsets {
                        let Some(c) = cs.next() else {
                            break;
                        };
                        advance(c, &mut cs, &self.classes);
                        *off = text.len() - cs.as_str().len();
                        n += 1;
                    }
                    n
                });
                let mut start = text.len() - tail.len();
                for &end in &offsets[..count] {
                    out.append(&text[start..end])?;
                    start = end;
                }
                tail = cs.as_str();
            }
        }
        Ok(out)
    }
}
