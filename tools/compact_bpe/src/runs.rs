// ASCII digits always form single pieces in the Qwen4 pattern. Group repeated
// literals between numeric fields within this one run, never across cuts or chats.
use std::collections::HashMap;

type Plan = (Vec<String>, Vec<u32>, String);
pub(crate) fn plan(text: &str) -> Option<Plan> {
    if text.len() < 512 || text.len() > (1 << 20) {
        return None;
    }
    let mut ids = HashMap::new();
    let mut runs = Vec::new();
    let mut ops = Vec::new();
    let (mut start, mut saved) = (0, 0);
    for (i, &b) in text.as_bytes().iter().enumerate() {
        if !b.is_ascii_digit() {
            continue;
        }
        // Both endpoints are at ASCII characters, hence UTF-8 boundaries.
        if start != i {
            let part = &text[start..i];
            let idx = match ids.get(part) {
                Some(&idx) => {
                    saved += part.len();
                    idx
                }
                None => {
                    if runs.len() == 512 {
                        return None;
                    }
                    let idx = runs.len() as u32 + 10;
                    ids.insert(part, idx);
                    runs.push(part);
                    idx
                }
            };
            ops.push(idx);
        }
        if ops.len() >= 65536 {
            return None;
        }
        ops.push((b - b'0') as u32);
        start = i + 1;
    }
    if saved < text.len() / 4 {
        return None;
    }
    Some((
        runs.into_iter().map(str::to_owned).collect(),
        ops,
        text[start..].to_owned(),
    ))
}
