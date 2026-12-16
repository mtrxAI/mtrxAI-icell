//! Token usage of sealed requests, for the hosting peer's accounting.
//!
//! The peer can no longer read responses, so it cannot count tokens itself. The cell scans
//! the engine's plaintext output for OpenAI `usage` objects and keeps only the three counters
//! under a request id the peer chose (`X-Mtrxai-Request-Id`). The peer reads them once with
//! `GET /mtrxai/v1/sealed/usage/{id}`. Counts reveal response length, which the relay already
//! sees from frame sizes; no content is stored.

use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

pub const REQUEST_ID_HEADER: &str = "x-mtrxai-request-id";
pub const USAGE_PATH_PREFIX: &str = "/mtrxai/v1/sealed/usage/";
const CAPACITY: usize = 4096;
/// Longest line buffered while looking for `usage` (non-streaming bodies can be large).
const MAX_LINE: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Default)]
pub struct UsageStore {
    inner: Mutex<(HashMap<String, Usage>, VecDeque<String>)>,
}

impl UsageStore {
    pub fn put(&self, id: &str, usage: Usage) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let (map, order) = &mut *guard;
        if map.insert(id.to_string(), usage).is_none() {
            order.push_back(id.to_string());
        }
        while order.len() > CAPACITY {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
    }

    /// Read-once.
    pub fn take(&self, id: &str) -> Option<Usage> {
        let mut guard = self.inner.lock().ok()?;
        let (map, order) = &mut *guard;
        let usage = map.remove(id)?;
        order.retain(|k| k != id);
        Some(usage)
    }
}

pub fn valid_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
}

/// Incremental scanner over the engine response (SSE lines or a JSON body).
#[derive(Default)]
pub struct UsageScanner {
    line: Vec<u8>,
    overflow: bool,
    latest: Option<Usage>,
}

impl UsageScanner {
    pub fn push(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                self.flush_line();
            } else if self.line.len() < MAX_LINE {
                self.line.push(b);
            } else {
                self.overflow = true;
            }
        }
    }

    pub fn finish(mut self) -> Option<Usage> {
        self.flush_line();
        self.latest
    }

    fn flush_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        if std::mem::take(&mut self.overflow) {
            return;
        }
        let text = String::from_utf8_lossy(&line);
        let payload = text.trim().trim_start_matches("data:").trim();
        if !payload.contains("\"usage\"") {
            return;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) {
            if let Some(usage) = parse_usage(&value) {
                self.latest = Some(usage);
            }
        }
    }
}

fn parse_usage(value: &serde_json::Value) -> Option<Usage> {
    let usage = value.get("usage")?;
    let get = |k: &str| usage.get(k).and_then(|v| v.as_u64());
    let prompt = get("prompt_tokens").or_else(|| get("input_tokens"))?;
    let completion = get("completion_tokens")
        .or_else(|| get("output_tokens"))
        .unwrap_or(0);
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: get("total_tokens").unwrap_or(prompt + completion),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_streaming_and_plain_usage() {
        let mut s = UsageScanner::default();
        s.push(b"data: {\"choices\":[]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,");
        s.push(b"\"completion_tokens\":5,\"total_tokens\":8}}\n\ndata: [DONE]\n\n");
        assert_eq!(
            s.finish(),
            Some(Usage {
                prompt_tokens: 3,
                completion_tokens: 5,
                total_tokens: 8
            })
        );
        let mut s = UsageScanner::default();
        s.push(br#"{"id":"x","usage":{"prompt_tokens":2,"completion_tokens":1}}"#);
        assert_eq!(s.finish().unwrap().total_tokens, 3);
    }

    #[test]
    fn store_is_read_once_and_bounded() {
        let store = UsageStore::default();
        store.put("a", Usage::default());
        assert!(store.take("a").is_some());
        assert!(store.take("a").is_none());
        for i in 0..CAPACITY + 10 {
            store.put(&i.to_string(), Usage::default());
        }
        assert!(store.take("0").is_none());
        assert!(store.take(&(CAPACITY + 9).to_string()).is_some());
    }

    #[test]
    fn request_ids_are_restricted() {
        assert!(valid_request_id("req-123_A"));
        assert!(!valid_request_id(""));
        assert!(!valid_request_id("../x"));
        assert!(!valid_request_id(&"a".repeat(65)));
    }
}
