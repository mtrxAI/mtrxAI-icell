//! `GET` / `PUT /mtrxai/v1/models/config`: see and change the settings of the models.

use super::settings::{self, ModelsFile, Settings};
use super::{
    authorized, bad_request, json_response, lifecycle, read_admin_body, safe_join,
    validate_filename, ModelsService,
};
use crate::llamacpp_status::{collect_model_ids, fetch_router_models, resolve_router_model_id};
use anyhow::Result;
use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::{Request, Response, StatusCode};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use tracing::{info, warn};

pub const PATH: &str = "/mtrxai/v1/models/config";

/// Either the whole file, or one section of it, or only the number of models.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    file: Option<String>,
    /// A model file, or `*` for all models.
    model: Option<String>,
    settings: Option<Settings>,
    /// The settings as llama-server flags.
    flags: Option<String>,
    models_max: Option<u32>,
}

impl ModelsService {
    pub(super) async fn get_settings(
        &self,
        req: Request<Incoming>,
    ) -> Result<Response<Full<Bytes>>> {
        if !authorized(&req, &self.config.cell_admin_token) {
            return json_response(StatusCode::UNAUTHORIZED, json!({ "error": "unauthorized" }));
        }
        json_response(StatusCode::OK, self.describe_settings().await)
    }

    pub(super) async fn put_settings(
        &self,
        req: Request<Incoming>,
    ) -> Result<Response<Full<Bytes>>> {
        if !authorized(&req, &self.config.cell_admin_token) {
            return json_response(StatusCode::UNAUTHORIZED, json!({ "error": "unauthorized" }));
        }
        let Some(body) = read_admin_body(req).await? else {
            return json_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                json!({ "error": "the settings are too long" }),
            );
        };
        let change = match serde_json::from_slice::<Change>(&body) {
            Ok(change) => change,
            Err(err) => return bad_request(&format!("invalid settings: {err}")),
        };

        // Held so that nobody else changes the file or stops the engine meanwhile.
        let mut engine = self.engine.lock().await;
        let old = settings::read(&self.config);
        let new = match self.apply_change(&old, change) {
            Ok(new) => new,
            Err(problem) => return bad_request(&problem),
        };
        if new != old {
            let max = crate::engine::models_max(&self.config);
            if let Err(err) = settings::write(&self.config, &new) {
                warn!(error = %err, "could not save the model settings");
                return json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({ "error": format!("could not save {}: {err}", settings::FILE_NAME) }),
                );
            }
            let restart = max != crate::engine::models_max(&self.config);
            if let Err(err) = lifecycle::apply_settings(&self.config, &mut engine, restart).await {
                warn!(error = %format!("{err:#}"), "llama-server refused the new settings");
                let _ = settings::write(&self.config, &old);
                if let Err(err) =
                    lifecycle::apply_settings(&self.config, &mut engine, restart).await
                {
                    warn!(error = %format!("{err:#}"), "llama-server did not take the old settings back");
                }
                return bad_request(
                    "the engine refused these settings, so the previous ones are still in use",
                );
            }
            info!("model settings changed");
        }
        drop(engine);
        json_response(StatusCode::OK, self.describe_settings().await)
    }

    fn apply_change(&self, old: &str, change: Change) -> Result<String, String> {
        if let Some(mut file) = change.file {
            if change.model.is_some() || change.settings.is_some() || change.flags.is_some() {
                return Err("send either the file or the settings of one model".into());
            }
            file = file.replace("\r\n", "\n");
            let read = settings::parse_file(&file);
            let mut problems = read.problems.clone();
            problems.extend(unsupported(&read));
            if !problems.is_empty() {
                return Err(problems.join("\n"));
            }
            return Ok(file);
        }
        let mut text = old.to_string();
        let given = match (change.settings, change.flags) {
            (Some(_), Some(_)) => return Err("send either settings or flags".into()),
            (None, Some(flags)) => Some(settings::parse_flags(&flags)?),
            (Some(raw), None) => {
                let mut checked = Settings::new();
                for (key, value) in raw {
                    let (key, value) = settings::setting(&key, &value)?;
                    checked.insert(key, value);
                }
                Some(checked)
            }
            (None, None) => None,
        };
        for key in given.iter().flat_map(Settings::keys) {
            if !settings::supported(key, crate::engine::supported_flags()) {
                return Err(not_in_engine(key));
            }
        }
        let model = match (&change.model, &given) {
            (None, None) if change.models_max.is_some() => None,
            (Some(model), Some(_)) => Some(model.as_str()),
            _ => return Err("send a model and its settings".into()),
        };
        if let Some(max) = change.models_max {
            if !(1..=64).contains(&max) {
                return Err("the number of loaded models is between 1 and 64".into());
            }
            text = settings::with_all_models(&text, Some(max), &settings::parse_file(&text).all);
        }
        if let (Some(model), Some(given)) = (model, given) {
            if model == settings::ALL_MODELS {
                let max = settings::parse_file(&text).models_max;
                return Ok(settings::with_all_models(&text, max, &given));
            }
            validate_filename(model).map_err(|e| e.to_string())?;
            let path = safe_join(&self.config.models_dir, model).map_err(|e| e.to_string())?;
            if !path.is_file() {
                return Err(format!("{model} is not in this cell"));
            }
            if !super::mmproj::has_usable_name(settings::stem(model)) {
                return Err(format!(
                    "{model} cannot have settings: its name has a character that the settings file does not allow"
                ));
            }
            text = settings::with_section(&text, model, &given);
        }
        Ok(text)
    }

    async fn describe_settings(&self) -> Value {
        let text = settings::read(&self.config);
        let file = settings::parse_file(&text);
        let router = fetch_router_models(&self.config, false)
            .await
            .unwrap_or_default();
        let ids = collect_model_ids(&self.config.models_dir, &HashMap::new());
        let models: Vec<Value> = ids
            .iter()
            .map(|id| {
                let mut model = router_state(&router, id);
                model["model"] = json!(id);
                model["settings"] = json!(file
                    .models
                    .get(settings::stem(id))
                    .cloned()
                    .unwrap_or_default());
                model
            })
            .collect();
        let mut problems = file.problems.clone();
        problems.extend(unsupported(&file));
        problems.extend(
            file.models
                .keys()
                .filter(|name| !ids.iter().any(|id| settings::stem(id) == name.as_str()))
                .map(|name| format!("[{name}] is not a model of this cell")),
        );
        json!({
            "file": text,
            "problems": problems,
            "models_max": file.models_max.unwrap_or(self.config.models_max),
            "defaults": crate::engine::default_settings(&self.config),
            "all": file.all,
            "models": models,
            "options": settings::options(crate::engine::supported_flags()),
        })
    }
}

fn not_in_engine(key: &str) -> String {
    format!("{key}: the llama.cpp version in this cell does not have it")
}

fn unsupported(file: &ModelsFile) -> Vec<String> {
    let mut keys: Vec<&String> = file
        .models
        .values()
        .chain([&file.all])
        .flat_map(Settings::keys)
        .filter(|key| !settings::supported(key, crate::engine::supported_flags()))
        .collect();
    keys.sort();
    keys.dedup();
    keys.into_iter().map(|key| not_in_engine(key)).collect()
}

/// What the router says about a model: its state, and for a loaded one the context it got and the
/// settings it runs with.
fn router_state(router: &Value, id: &str) -> Value {
    let entry = resolve_router_model_id(router, id).and_then(|found| {
        router["data"]
            .as_array()?
            .iter()
            .find(|e| e["id"].as_str() == Some(&found))
    });
    let Some(entry) = entry else {
        return json!({ "status": "unloaded" });
    };
    let status = &entry["status"];
    let value = status["value"].as_str().unwrap_or("unloaded");
    let mut out = json!({ "status": value });
    if status["failed"].as_bool() == Some(true) {
        out["status"] = json!("failed");
        out["exit_code"] = status["exit_code"].clone();
    }
    if matches!(value, "loaded" | "sleeping") {
        let args: Vec<&str> = status["args"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        out["running"] = json!(running_settings(&args));
        if let Some(context) = [&entry["context_length"], &entry["meta"]["n_ctx"]]
            .into_iter()
            .find_map(Value::as_u64)
        {
            out["context"] = json!(context);
        }
    }
    out
}

/// The settings among a model's command line; the rest (paths, port) is nobody's business.
fn running_settings(args: &[&str]) -> Settings {
    let mut out = Settings::new();
    for (i, arg) in args.iter().enumerate() {
        if !arg.starts_with('-') || settings::find_option(arg.trim_start_matches('-')).is_none() {
            continue;
        }
        let value = args
            .get(i + 1)
            .filter(|v| !v.starts_with('-') || v.parse::<f64>().is_ok())
            .copied()
            .unwrap_or("true");
        if let Ok((key, value)) = settings::setting(arg, value) {
            out.insert(key, value);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_model_shows_what_it_runs_with() {
        let router = json!({ "data": [{
            "id": "m",
            "context_length": 8192,
            "status": { "value": "loaded", "args": [
                "/app/llama-server", "--host", "127.0.0.1", "--ctx-size", "8192", "--swa-full",
                "--no-jinja", "--n-gpu-layers", "-1", "--mmproj", "/models/m.mmproj.gguf", "--no-slots",
            ]},
        }, { "id": "bad", "status": { "value": "unloaded", "failed": true, "exit_code": 1 } }]});
        assert_eq!(
            router_state(&router, "m.gguf"),
            json!({ "status": "loaded", "context": 8192, "running": {
                "ctx-size": "8192", "swa-full": "true", "jinja": "false", "n-gpu-layers": "-1",
            }})
        );
        assert_eq!(
            router_state(&router, "bad.gguf"),
            json!({ "status": "failed", "exit_code": 1 })
        );
        assert_eq!(
            router_state(&router, "new.gguf"),
            json!({ "status": "unloaded" })
        );
    }
}
