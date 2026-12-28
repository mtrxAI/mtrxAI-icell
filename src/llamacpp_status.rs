use crate::config::Config;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Returns model id -> router status string (e.g. `loaded`, `unloaded`).
pub fn parse_router_model_states(payload: &Value) -> HashMap<String, String> {
    let Some(data) = payload.get("data").and_then(|d| d.as_array()) else {
        return HashMap::new();
    };

    let mut states = HashMap::new();
    for entry in data {
        let Some(id) = entry.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let status = entry
            .get("status")
            .and_then(parse_router_status_value)
            .unwrap_or_else(|| "unloaded".to_string());
        states.insert(id.to_string(), status);
    }
    states
}

fn parse_router_status_value(status: &Value) -> Option<String> {
    if let Some(value) = status.as_str() {
        return Some(value.to_string());
    }
    status
        .get("value")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

pub fn router_status_is_loaded(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "loaded" | "loading" | "sleeping" | "running"
    )
}

pub fn model_path_matches(loaded_path: &str, model_id: &str) -> bool {
    let loaded = Path::new(loaded_path);
    let model = Path::new(model_id);
    if loaded == model {
        return true;
    }
    if loaded.ends_with(model) {
        return true;
    }
    loaded
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == model_id)
}

pub fn is_model_loaded(
    model_id: &str,
    single_model_path: Option<&str>,
    router_states: &HashMap<String, String>,
) -> bool {
    if single_model_path.is_some_and(|path| model_path_matches(path, model_id)) {
        return true;
    }
    if router_state_is_loaded(router_states, model_id) {
        return true;
    }
    let stem = gguf_stem(model_id);
    if stem != model_id && router_state_is_loaded(router_states, stem) {
        return true;
    }
    router_states.keys().any(|router_id| {
        router_id_matches_local_ref(router_id, model_id)
            && router_state_is_loaded(router_states, router_id)
    })
}

fn router_state_is_loaded(states: &HashMap<String, String>, key: &str) -> bool {
    states
        .get(key)
        .is_some_and(|status| router_status_is_loaded(status))
}

fn router_id_matches_local_ref(router_id: &str, model_ref: &str) -> bool {
    let stem = gguf_stem(model_ref);
    router_id == model_ref
        || router_id == stem
        || Path::new(router_id)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name == model_ref || name == stem)
}

pub fn loaded_status_json() -> Value {
    serde_json::json!({
        "loaded": true,
        "processor": "gpu",
        "cpu_pct": 0,
        "gpu_pct": 100
    })
}

pub fn unloaded_status_json() -> Value {
    serde_json::json!({
        "loaded": false,
        "processor": "unknown",
        "cpu_pct": 0,
        "gpu_pct": 0
    })
}

pub async fn fetch_router_models(config: &Config, reload: bool) -> Option<Value> {
    let upstream_base = config.upstream_base();
    let base = upstream_base.trim_end_matches('/');
    let url = if reload {
        format!("{base}/models?reload=1")
    } else {
        format!("{base}/models")
    };
    let client = config
        .engine_client(std::time::Duration::from_secs(30))
        .ok()?;
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

pub async fn fetch_router_model_states(config: &Config) -> HashMap<String, String> {
    let Some(payload) = fetch_router_models(config, false).await else {
        return HashMap::new();
    };
    parse_router_model_states(&payload)
}

fn gguf_stem(filename: &str) -> &str {
    filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))
        .unwrap_or(filename)
}

fn router_entry_matches_ref(id: &str, entry: &Value, model_ref: &str) -> bool {
    let stem = gguf_stem(model_ref);
    if id == model_ref || id == stem {
        return true;
    }
    if Path::new(id)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == model_ref || name == stem)
    {
        return true;
    }
    if let Some(aliases) = entry.get("aliases").and_then(|v| v.as_array()) {
        for alias in aliases {
            if let Some(alias) = alias.as_str() {
                if alias == model_ref || alias == stem {
                    return true;
                }
            }
        }
    }
    false
}

/// Map a local `.gguf` filename (or stem) to the router model id from `GET /models`.
pub fn resolve_router_model_id(payload: &Value, model_ref: &str) -> Option<String> {
    let data = payload.get("data").and_then(|d| d.as_array())?;
    for entry in data {
        let Some(id) = entry.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        if router_entry_matches_ref(id, entry, model_ref) {
            return Some(id.to_string());
        }
    }
    None
}

pub fn router_load_error_is_already_running(status: reqwest::StatusCode, body: &str) -> bool {
    status == reqwest::StatusCode::BAD_REQUEST
        && body.to_ascii_lowercase().contains("already running")
}

pub fn collect_model_ids(models_dir: &str, router_states: &HashMap<String, String>) -> Vec<String> {
    let mut ids = HashSet::new();
    if let Ok(rd) = std::fs::read_dir(models_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            let is_gguf = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().ends_with(".gguf"));
            if !is_gguf {
                continue;
            }
            if let Some(id) = path.file_name().and_then(|n| n.to_str()) {
                // Projectors are not models: they ride along with their vision model.
                if !crate::models::mmproj::is_mmproj(id) {
                    ids.insert(id.to_string());
                }
            }
        }
    }
    for id in router_states.keys() {
        // A dedicated llama-server (vision models) names its model by full path: that is the
        // file already found above.
        let id = if Path::new(id).is_absolute() {
            Path::new(id)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(id)
        } else {
            id
        };
        if id.to_ascii_lowercase().ends_with(".gguf") && !crate::models::mmproj::is_mmproj(id) {
            ids.insert(id.to_string());
        }
    }
    let mut sorted: Vec<_> = ids.into_iter().collect();
    sorted.sort();
    sorted
}

pub fn model_entry(id: &str, loaded: bool) -> Value {
    serde_json::json!({
        "id": id,
        "object": "model",
        "created": 0,
        "owned_by": "inference-cell",
        "_status": if loaded { loaded_status_json() } else { unloaded_status_json() },
    })
}

/// Model entry, flagged `vision` when a paired projector sits next to the model file.
pub fn model_entry_in(models_dir: &str, id: &str, loaded: bool) -> Value {
    let mut v = model_entry(id, loaded);
    let vision =
        crate::models::mmproj::find_for_model(&std::path::Path::new(models_dir).join(id)).is_some();
    if vision {
        v["vision"] = serde_json::json!(true);
    }
    v
}

pub fn build_v1_models_payload(
    models_dir: &str,
    single_model_path: Option<&str>,
    router_states: &HashMap<String, String>,
) -> Value {
    let ids = collect_model_ids(models_dir, router_states);
    let data: Vec<Value> = ids
        .iter()
        .map(|id| {
            let loaded = is_model_loaded(id, single_model_path, router_states);
            model_entry_in(models_dir, id, loaded)
        })
        .collect();
    serde_json::json!({ "object": "list", "data": data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projectors_are_hidden_and_mark_vision_models() {
        let dir = std::env::temp_dir().join(format!("icell-status-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "gemma-3-4b-it-Q4_K_M.gguf",
            "gemma-3-4b-it-Q4_K_M.mmproj.gguf",
            "llama-3.2-1b-Q4_K_M.gguf",
            "mmproj-F16.gguf",
        ] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let d = dir.display().to_string();
        let v = build_v1_models_payload(&d, None, &HashMap::new());
        let data = v["data"].as_array().unwrap();
        let ids: Vec<&str> = data.iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            vec!["gemma-3-4b-it-Q4_K_M.gguf", "llama-3.2-1b-Q4_K_M.gguf"]
        );
        assert_eq!(data[0]["vision"], true);
        assert!(data[1].get("vision").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_loaded_by_full_path_is_listed_once() {
        let dir = std::env::temp_dir().join(format!("icell-path-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("gemma.gguf"), b"x").unwrap();
        std::fs::write(dir.join("other.gguf"), b"x").unwrap();
        let loaded = dir.join("gemma.gguf").display().to_string();
        let payload = serde_json::json!({ "data": [{ "id": loaded }] });
        let v = build_v1_models_payload(
            &dir.display().to_string(),
            Some(&loaded),
            &parse_router_model_states(&payload),
        );
        let models: Vec<(&str, bool)> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                (
                    m["id"].as_str().unwrap(),
                    m["_status"]["loaded"].as_bool().unwrap(),
                )
            })
            .collect();
        assert_eq!(models, vec![("gemma.gguf", true), ("other.gguf", false)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_router_status_object_and_string() {
        let payload = serde_json::json!({
            "data": [
                { "id": "a.gguf", "status": { "value": "loaded" } },
                { "id": "b.gguf", "status": "unloaded" }
            ]
        });
        let states = parse_router_model_states(&payload);
        assert_eq!(states.get("a.gguf").map(String::as_str), Some("loaded"));
        assert_eq!(states.get("b.gguf").map(String::as_str), Some("unloaded"));
    }

    #[test]
    fn router_loaded_status_values() {
        assert!(router_status_is_loaded("loaded"));
        assert!(router_status_is_loaded("loading"));
        assert!(!router_status_is_loaded("unloaded"));
    }

    #[test]
    fn model_path_matches_basename_and_suffix() {
        assert!(model_path_matches("/models/foo.gguf", "foo.gguf"));
        assert!(model_path_matches("models/foo.gguf", "foo.gguf"));
        assert!(!model_path_matches("/models/foo.gguf", "bar.gguf"));
    }

    #[test]
    fn is_model_loaded_uses_router_state_in_router_mode() {
        let mut states = HashMap::new();
        states.insert("a.gguf".to_string(), "loaded".to_string());
        assert!(is_model_loaded("a.gguf", None, &states));
        assert!(!is_model_loaded("b.gguf", None, &states));
    }

    #[test]
    fn is_model_loaded_uses_single_model_path() {
        assert!(is_model_loaded(
            "foo.gguf",
            Some("/models/foo.gguf"),
            &HashMap::new()
        ));
    }

    #[test]
    fn is_model_loaded_matches_router_stem_ids() {
        let mut states = HashMap::new();
        states.insert("gemma-4".to_string(), "loaded".to_string());
        assert!(is_model_loaded("gemma-4.gguf", None, &states));
    }

    #[test]
    fn resolve_router_model_id_matches_stem_and_filename() {
        let payload = serde_json::json!({
            "data": [
                { "id": "gemma-4-12b-it-qat-q4_0", "status": { "value": "unloaded" } },
                { "id": "other.gguf", "aliases": ["alias-model"], "status": { "value": "unloaded" } }
            ]
        });
        assert_eq!(
            resolve_router_model_id(&payload, "gemma-4-12b-it-qat-q4_0.gguf").as_deref(),
            Some("gemma-4-12b-it-qat-q4_0")
        );
        assert_eq!(
            resolve_router_model_id(&payload, "alias-model.gguf").as_deref(),
            Some("other.gguf")
        );
    }

    #[test]
    fn router_load_error_is_already_running_detects_message() {
        assert!(router_load_error_is_already_running(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":"model is already running"}"#
        ));
    }

    #[test]
    fn build_payload_marks_router_loaded_models() {
        let mut states = HashMap::new();
        states.insert("remote.gguf".to_string(), "loaded".to_string());
        let payload = build_v1_models_payload("/models", None, &states);
        let data = payload.get("data").and_then(|d| d.as_array()).unwrap();
        let remote = data
            .iter()
            .find(|m| m.get("id").and_then(|v| v.as_str()) == Some("remote.gguf"))
            .unwrap();
        assert_eq!(
            remote
                .get("_status")
                .and_then(|s| s.get("loaded"))
                .and_then(|v| v.as_bool()),
            Some(true)
        );
    }
}
