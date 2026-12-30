//! Multimodal projector (`mmproj`) files for vision models.
//!
//! A pull from a Hugging Face repo that ships an `mmproj*.gguf` stores it next to the model as
//! `<model stem>.mmproj.gguf`, so the pairing is explicit even when several models share the
//! models folder (repos often use generic names such as `mmproj-F16.gguf`). llama-server's router
//! does not pair files in a flat folder by itself: a preset file tells it which projector goes
//! with which model, which enables image input on `/v1/chat/completions`.

use crate::config::Config;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use tracing::warn;

pub fn is_mmproj(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf") && lower.contains("mmproj")
}

/// Stored name of the projector that belongs to `model_filename`.
pub fn sidecar_name(model_filename: &str) -> String {
    let stem = model_filename
        .strip_suffix(".gguf")
        .unwrap_or(model_filename);
    format!("{stem}.mmproj.gguf")
}

/// Projector for a model file: `<stem>.mmproj.gguf`, else `mmproj-<stem>.gguf` (ggml-org naming).
/// `LLAMA_NO_MMPROJ=1` turns image input off.
pub fn find_for_model(model_path: &Path) -> Option<PathBuf> {
    if std::env::var("LLAMA_NO_MMPROJ")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return None;
    }
    let name = model_path.file_name()?.to_str()?;
    if is_mmproj(name) {
        return None;
    }
    let dir = model_path.parent()?;
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    [sidecar_name(name), format!("mmproj-{stem}.gguf")]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
}

/// Write the router's preset file: one section per model, named as the router names the models of
/// its folder (without `.gguf`). The alias makes the file name, which `/v1/models` lists, work too.
/// The router reads the file at startup and on every reload.
pub fn write_preset(config: &Config) -> Result<PathBuf> {
    let path = std::env::temp_dir().join(format!("mtrxai-icell-models-{}.ini", config.llama_port));
    std::fs::write(&path, preset(Path::new(&config.models_dir)))
        .with_context(|| format!("write {}", path.display()))?;
    Ok(path)
}

fn preset(models_dir: &Path) -> String {
    let mut models: Vec<PathBuf> = std::fs::read_dir(models_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    models.sort();
    let mut out = String::new();
    for model in models {
        let Some(stem) = model
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".gguf"))
        else {
            continue;
        };
        if is_mmproj(&format!("{stem}.gguf")) {
            continue;
        }
        let projector = find_for_model(&model).map(|p| p.display().to_string());
        // The file has no quoting, and one bad line would keep the engine from starting.
        if [Some(stem), projector.as_deref()]
            .into_iter()
            .flatten()
            .any(|s| s.contains(['[', ']', ';', '#', ':', ',', '\n', '\r']))
        {
            if projector.is_some() {
                warn!(model = %stem, "image input is off: unsupported character in the file name");
            }
            continue;
        }
        out.push_str(&format!("[{stem}]\nalias = {stem}.gguf\n"));
        if let Some(projector) = projector {
            out.push_str(&format!("mmproj = {projector}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(is_mmproj("mmproj-F16.gguf"));
        assert!(is_mmproj("gemma-3-4b-it-Q4_K_M.mmproj.gguf"));
        assert!(!is_mmproj("gemma-3-4b-it-Q4_K_M.gguf"));
        assert_eq!(
            sidecar_name("gemma-3-4b-it-Q4_K_M.gguf"),
            "gemma-3-4b-it-Q4_K_M.mmproj.gguf"
        );
    }

    #[test]
    fn finds_paired_projector_only() {
        let dir = std::env::temp_dir().join(format!("icell-mmproj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vision = dir.join("gemma-3-4b-it-Q4_K_M.gguf");
        let text = dir.join("llama-3.2-1b-Q4_K_M.gguf");
        let ggml = dir.join("SmolVLM-500M-Q8_0.gguf");
        for p in [&vision, &text, &ggml] {
            std::fs::write(p, b"x").unwrap();
        }
        std::fs::write(dir.join("gemma-3-4b-it-Q4_K_M.mmproj.gguf"), b"x").unwrap();
        std::fs::write(dir.join("mmproj-SmolVLM-500M-Q8_0.gguf"), b"x").unwrap();
        // A generic projector from another pull is never attached to an unrelated model.
        std::fs::write(dir.join("mmproj-F16.gguf"), b"x").unwrap();

        assert_eq!(
            find_for_model(&vision),
            Some(dir.join("gemma-3-4b-it-Q4_K_M.mmproj.gguf"))
        );
        assert_eq!(
            find_for_model(&ggml),
            Some(dir.join("mmproj-SmolVLM-500M-Q8_0.gguf"))
        );
        assert_eq!(find_for_model(&text), None);
        assert_eq!(find_for_model(&dir.join("mmproj-F16.gguf")), None);

        // Every model answers to its file name; a name the router could not read is left out.
        std::fs::write(dir.join("odd;name.gguf"), b"x").unwrap();
        std::fs::write(dir.join("odd;name.mmproj.gguf"), b"x").unwrap();
        let d = dir.display();
        assert_eq!(
            preset(&dir),
            format!(
                "[SmolVLM-500M-Q8_0]\nalias = SmolVLM-500M-Q8_0.gguf\nmmproj = {d}/mmproj-SmolVLM-500M-Q8_0.gguf\n\
                 [gemma-3-4b-it-Q4_K_M]\nalias = gemma-3-4b-it-Q4_K_M.gguf\nmmproj = {d}/gemma-3-4b-it-Q4_K_M.mmproj.gguf\n\
                 [llama-3.2-1b-Q4_K_M]\nalias = llama-3.2-1b-Q4_K_M.gguf\n"
            )
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
