//! Settings of each model: context size, layers on the GPU, MoE cache and so on.
//!
//! They live in one INI file in the models folder, in the format of llama-server's
//! `--models-preset`: a `[model name]` section per model and `[*]` for all of them. The cell never
//! hands that file to the engine. It reads it, keeps what [`OPTIONS`] allows and writes the
//! router's own preset file from it (see [`super::mmproj`]), so a file put in the volume by hand
//! cannot turn on an engine feature that stores or exposes conversations.

use crate::config::Config;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

pub const FILE_NAME: &str = "models.ini";
/// Section for every model, also in llama.cpp.
pub const ALL_MODELS: &str = "*";
/// Not a model option: the cell passes it to the router.
const MODELS_MAX: &str = "models-max";

/// Option (long flag without dashes) to value.
pub type Settings = BTreeMap<String, String>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A whole number, not below the given one.
    Int(i64),
    Float,
    /// On or off; `--no-<key>` turns it off.
    Bool,
    /// Can only be turned on.
    Flag,
    Choice(&'static [&'static str]),
    Text,
}

pub struct ModelOption {
    pub key: &'static str,
    /// Other names, without dashes.
    pub aliases: &'static [&'static str],
    pub kind: Kind,
    pub help: &'static str,
}

const fn opt(
    key: &'static str,
    aliases: &'static [&'static str],
    kind: Kind,
    help: &'static str,
) -> ModelOption {
    ModelOption {
        key,
        aliases,
        kind,
        help,
    }
}

const KV_TYPES: Kind = Kind::Choice(&[
    "f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl",
]);
const ON_OFF_AUTO: Kind = Kind::Choice(&["auto", "on", "off"]);

/// llama-server options that only change speed, memory and sampling. Everything else is refused:
/// several options can persist or expose conversations (`--slots`, `--slot-save-path`,
/// `--log-prompts-dir`, `--log-file`, `--verbose`), open new surfaces (`--tools`, `--connect`,
/// `--ui-mcp-proxy`, `--media-path`, `--metrics`, `--props`), read files (`--model`, `--lora`) or
/// move the engine off loopback (`--host`, `--port`, `--api-key`).
#[rustfmt::skip]
pub const OPTIONS: &[ModelOption] = &[
    opt("ctx-size", &["c"], Kind::Int(0), "Context size in tokens (0 = the model's own)"),
    opt("n-gpu-layers", &["ngl", "gpu-layers"], Kind::Text, "Layers kept in GPU memory: a number, auto or all"),
    opt("n-cpu-moe", &["ncmoe"], Kind::Int(0), "MoE models: layers whose experts stay in RAM"),
    opt("cpu-moe", &["cmoe"], Kind::Flag, "MoE models: keep all experts in RAM"),
    opt("moe-cache-mib", &[], Kind::Int(0), "MoE models: GPU cache in MiB for the experts kept in RAM"),
    opt("moe-cache-host-mib", &[], Kind::Int(0), "MoE models: RAM cache in MiB for models that do not fit in RAM"),
    opt("moe-cache-cpu-share", &[], Kind::Float, "MoE models: share of cache misses computed by the CPU, 0 to 1"),
    opt("moe-cache-fit", &[], Kind::Flag, "MoE models: choose the cache settings from the free memory"),
    opt("fit", &[], Kind::Choice(&["on", "off"]), "Adjust what is not set so that the model fits in memory"),
    opt("fit-target", &["fitt"], Kind::Text, "GPU memory in MiB to leave free with fit"),
    opt("fit-ctx", &["fitc"], Kind::Int(0), "Smallest context that fit may choose"),
    opt("flash-attn", &["fa"], ON_OFF_AUTO, "Flash attention"),
    opt("cache-type-k", &["ctk"], KV_TYPES, "Type of the context cache, keys (q8_0 halves its memory)"),
    opt("cache-type-v", &["ctv"], KV_TYPES, "Type of the context cache, values"),
    opt("kv-offload", &["kvo"], Kind::Bool, "Keep the context cache on the GPU"),
    opt("op-offload", &[], Kind::Bool, "Let the GPU work on tensors kept in RAM"),
    opt("parallel", &["np"], Kind::Int(-1), "Requests answered at the same time; they share the context"),
    opt("threads", &["t"], Kind::Int(-1), "CPU threads for generation"),
    opt("threads-batch", &["tb"], Kind::Int(-1), "CPU threads for reading the prompt"),
    opt("batch-size", &["b"], Kind::Int(1), "Prompt tokens per batch"),
    opt("ubatch-size", &["ub"], Kind::Int(1), "Prompt tokens per physical batch"),
    opt("cont-batching", &["cb"], Kind::Bool, "Continuous batching"),
    opt("kv-unified", &["kvu"], Kind::Bool, "One context cache shared by all parallel requests"),
    opt("swa-full", &[], Kind::Flag, "Full-size sliding window cache"),
    opt("cache-ram", &["cram"], Kind::Int(-1), "RAM in MiB for earlier prompts (-1 = no limit, 0 = off)"),
    opt("cache-reuse", &[], Kind::Int(0), "Smallest piece of an earlier prompt to reuse"),
    opt("ctx-checkpoints", &["ctxcp", "swa-checkpoints"], Kind::Int(0), "Context checkpoints per slot"),
    opt("split-mode", &["sm"], Kind::Choice(&["none", "layer", "row", "tensor"]), "How several GPUs share the model"),
    opt("tensor-split", &["ts"], Kind::Text, "Share of each GPU, such as 3,1"),
    opt("main-gpu", &["mg"], Kind::Int(0), "GPU to use when the model is not split"),
    opt("device", &["dev"], Kind::Text, "Devices to use, separated by commas (none = CPU)"),
    opt("override-tensor", &["ot"], Kind::Text, "Where to keep tensors, as pattern=buffer type"),
    opt("load-mode", &["lm"], Kind::Text, "How the model file is read: auto, none, mmap, mlock…"),
    opt("mlock", &[], Kind::Flag, "Keep the model in RAM, never in swap"),
    opt("no-mmap", &[], Kind::Flag, "Read the whole model instead of mapping the file"),
    opt("numa", &[], Kind::Choice(&["distribute", "isolate", "numactl"]), "Optimizations for NUMA computers"),
    opt("prio", &[], Kind::Int(-1), "Thread priority, -1 to 3"),
    opt("poll", &[], Kind::Int(0), "Polling while waiting for work, 0 to 100"),
    opt("warmup", &[], Kind::Bool, "Empty run after loading"),
    opt("sleep-idle-seconds", &[], Kind::Int(-1), "Free the memory after this many idle seconds"),
    opt("mmproj-offload", &[], Kind::Bool, "Keep the image and audio part on the GPU"),
    opt("image-min-tokens", &[], Kind::Int(0), "Fewest tokens per image"),
    opt("image-max-tokens", &[], Kind::Int(0), "Most tokens per image"),
    opt("jinja", &[], Kind::Bool, "Use the model's chat template engine"),
    opt("chat-template-kwargs", &[], Kind::Text, "Chat template parameters, as a JSON object"),
    opt("reasoning", &["rea"], ON_OFF_AUTO, "Let the model think before it answers"),
    opt("reasoning-effort", &[], Kind::Text, "How much to think: default, minimal, low, medium, high…"),
    opt("reasoning-budget", &[], Kind::Int(-1), "Most tokens spent thinking (-1 = no limit)"),
    opt("reasoning-format", &[], Kind::Text, "How the thinking is returned: auto, none, deepseek…"),
    opt("n-predict", &["n", "predict"], Kind::Int(-2), "Most tokens in an answer (-1 = no limit)"),
    opt("temp", &["temperature"], Kind::Float, "Temperature, when the request has none"),
    opt("top-k", &[], Kind::Int(0), "Top-k, when the request has none"),
    opt("top-p", &[], Kind::Float, "Top-p, when the request has none"),
    opt("min-p", &[], Kind::Float, "Min-p, when the request has none"),
    opt("repeat-penalty", &[], Kind::Float, "Repeat penalty, when the request has none"),
    opt("presence-penalty", &[], Kind::Float, "Presence penalty, when the request has none"),
    opt("frequency-penalty", &[], Kind::Float, "Frequency penalty, when the request has none"),
    opt("seed", &["s"], Kind::Int(-1), "Random seed, when the request has none"),
    opt("rope-scaling", &[], Kind::Choice(&["none", "linear", "yarn"]), "RoPE scaling method"),
    opt("rope-scale", &[], Kind::Float, "RoPE context scaling factor"),
    opt("rope-freq-base", &[], Kind::Float, "RoPE base frequency"),
    opt("rope-freq-scale", &[], Kind::Float, "RoPE frequency scaling factor"),
    opt("yarn-orig-ctx", &[], Kind::Int(0), "YaRN: the context the model was trained with"),
];

/// Negative short forms, which do not follow the `no-` rule.
const NEGATED: &[(&str, &str)] = &[("nocb", "cont-batching"), ("nkvo", "kv-offload")];

/// The option that `name` (without dashes) stands for, and whether `name` turns it off.
pub fn find_option(name: &str) -> Option<(&'static ModelOption, bool)> {
    let by_name = |n: &str| {
        OPTIONS
            .iter()
            .find(|o| o.key == n || o.aliases.contains(&n))
    };
    if let Some(option) = by_name(name) {
        return Some((option, false));
    }
    let positive = NEGATED
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, key)| *key)
        .or_else(|| name.strip_prefix("no-"))?;
    by_name(positive)
        .filter(|o| o.kind == Kind::Bool)
        .map(|o| (o, true))
}

fn truthy(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "on" | "1" | "yes" | "enabled" => Some(true),
        "false" | "off" | "0" | "no" | "disabled" => Some(false),
        _ => None,
    }
}

/// A preset file has no quoting: these would end the value, or start another line.
pub fn fits_in_file(value: &str) -> bool {
    !value.contains([';', '#']) && !value.chars().any(char::is_control) && value.trim() == value
}

/// One setting under its full name, with its value checked.
pub fn setting(name: &str, value: &str) -> Result<(String, String), String> {
    let name = name.trim();
    let bare = name.trim_start_matches('-');
    // llama.cpp also takes the names of its environment variables.
    let bare = match bare.strip_prefix("LLAMA_ARG_") {
        Some(env) => env.to_ascii_lowercase().replace('_', "-"),
        None => bare.to_string(),
    };
    let Some((option, negated)) = find_option(&bare) else {
        return Err(format!("“{name}” cannot be set in a sealed inference cell"));
    };
    let value = value.trim();
    let bad = |expected: &str| Err(format!("{}: “{value}” is not {expected}", option.key));
    if value.is_empty() {
        return Err(format!("{}: the value is missing", option.key));
    }
    if value.len() > 4096 || !fits_in_file(value) {
        return bad("a value that a settings file can hold");
    }
    let value = match option.kind {
        Kind::Bool | Kind::Flag => match truthy(value) {
            Some(on) => (on != negated).to_string(),
            None => return bad("true or false"),
        },
        Kind::Int(min) => match value.parse::<i64>() {
            Ok(n) if n >= min && n <= i64::from(u32::MAX) => n.to_string(),
            _ => return bad(&format!("a whole number from {min}")),
        },
        Kind::Float => match value.parse::<f64>() {
            Ok(n) if n.is_finite() => value.to_string(),
            _ => return bad("a number"),
        },
        Kind::Choice(all) => {
            let lower = value.to_ascii_lowercase();
            if !all.contains(&lower.as_str()) {
                return bad(&format!("one of {}", all.join(", ")));
            }
            lower
        }
        Kind::Text if option.key == "n-gpu-layers" => {
            if value.parse::<i32>().is_err() && !matches!(value, "auto" | "all") {
                return bad("a number, auto or all");
            }
            value.to_string()
        }
        Kind::Text if option.key == "chat-template-kwargs" => {
            if !serde_json::from_str::<serde_json::Value>(value).is_ok_and(|v| v.is_object()) {
                return bad("a JSON object");
            }
            value.to_string()
        }
        Kind::Text => value.to_string(),
    };
    Ok((option.key.to_string(), value))
}

/// Split a command line into words; quotes keep spaces together.
fn words(text: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut word: Option<String> = None;
    let mut quote = None;
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.get_or_insert_default().push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            None if c.is_whitespace() => out.extend(word.take()),
            None => word.get_or_insert_default().push(c),
        }
    }
    if quote.is_some() {
        return Err("a quote is not closed".into());
    }
    out.extend(word);
    Ok(out)
}

/// Settings written as llama-server flags, such as `-c 8192 --n-cpu-moe 20 --jinja`.
pub fn parse_flags(text: &str) -> Result<Settings, String> {
    let tokens = words(text)?;
    let mut out = Settings::new();
    let mut i = 0;
    while i < tokens.len() {
        // A copied command may still have the line ends of a shell.
        if tokens[i] == "\\" {
            i += 1;
            continue;
        }
        if !tokens[i].starts_with('-') {
            return Err(format!("“{}” is not a flag", tokens[i]));
        }
        let (flag, inline) = match tokens[i].split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (tokens[i].as_str(), None),
        };
        let takes_value = find_option(flag.trim_start_matches('-'))
            .is_none_or(|(o, _)| !matches!(o.kind, Kind::Bool | Kind::Flag));
        let value = match (inline, takes_value) {
            (Some(v), _) => v,
            (None, false) => "true",
            (None, true) => {
                let next = tokens.get(i + 1).map(String::as_str).unwrap_or("");
                // `-1` is a value, `-c` is the next flag.
                if next.starts_with('-') && next.parse::<f64>().is_err() {
                    ""
                } else {
                    i += 1;
                    next
                }
            }
        };
        let (key, value) = setting(flag, value)?;
        add(&mut out, key, value);
        i += 1;
    }
    Ok(out)
}

/// The last value of a repeated flag counts, except where llama.cpp adds them up.
pub fn add(settings: &mut Settings, key: String, value: String) {
    match settings.get_mut(&key) {
        Some(old) if key == "override-tensor" => {
            old.push(',');
            old.push_str(&value);
        }
        _ => {
            settings.insert(key, value);
        }
    }
}

/// The settings file, read.
#[derive(Debug, Default, PartialEq)]
pub struct ModelsFile {
    pub models_max: Option<u32>,
    pub all: Settings,
    /// By model name without `.gguf`, as the router names models.
    pub models: BTreeMap<String, Settings>,
    /// Lines that do not count, and why.
    pub problems: Vec<String>,
}

pub fn stem(model: &str) -> &str {
    model.strip_suffix(".gguf").unwrap_or(model)
}

fn header(line: &str) -> Option<&str> {
    let line = line.trim();
    let (name, rest) = line.strip_prefix('[')?.split_once(']')?;
    let rest = rest.trim();
    (rest.is_empty() || rest.starts_with([';', '#'])).then(|| name.trim())
}

pub fn parse_file(text: &str) -> ModelsFile {
    let mut out = ModelsFile::default();
    let mut section: Option<String> = None;
    for (n, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let at = |problem: String| format!("line {}: {problem}", n + 1);
        if let Some(name) = header(line) {
            let name = stem(name).to_string();
            if name != ALL_MODELS {
                out.models.entry(name.clone()).or_default();
            }
            section = Some(name);
            continue;
        }
        let content = line.split([';', '#']).next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let Some((key, value)) = content.split_once('=') else {
            out.problems
                .push(at(format!("“{content}” is not “name = value”")));
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        let Some(name) = &section else {
            if key != "version" {
                out.problems
                    .push(at(format!("“{key}” comes before the first [model]")));
            }
            continue;
        };
        if key.trim_start_matches('-') == MODELS_MAX {
            match value.parse::<u32>() {
                _ if name != ALL_MODELS => out
                    .problems
                    .push(at(format!("{MODELS_MAX} belongs to [{ALL_MODELS}]"))),
                Ok(max) if (1..=64).contains(&max) => out.models_max = Some(max),
                _ => out.problems.push(at(format!(
                    "{MODELS_MAX}: “{value}” is not between 1 and 64"
                ))),
            }
            continue;
        }
        match setting(key, value) {
            Ok((key, value)) => {
                let target = if name == ALL_MODELS {
                    &mut out.all
                } else {
                    out.models.entry(name.clone()).or_default()
                };
                target.insert(key, value);
            }
            Err(problem) => out.problems.push(at(problem)),
        }
    }
    out
}

/// `text` with the settings of one section replaced; the rest, comments included, stays.
pub fn with_section(text: &str, name: &str, settings: &Settings) -> String {
    let mut before = Vec::new();
    let mut comments = Vec::new();
    let mut after = Vec::new();
    let mut found = false;
    let mut inside = false;
    for line in text.lines() {
        if let Some(h) = header(line) {
            inside = stem(h) == stem(name);
            if inside {
                found = true;
                continue;
            }
        }
        if inside {
            if line.trim_start().starts_with([';', '#']) {
                comments.push(line);
            }
        } else if found {
            after.push(line);
        } else {
            before.push(line);
        }
    }
    let mut out = before.join("\n").trim_end().to_string();
    if !settings.is_empty() || !comments.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("[{}]\n", stem(name)));
        for comment in comments {
            out.push_str(comment);
            out.push('\n');
        }
        for (key, value) in settings {
            out.push_str(&format!("{key} = {value}\n"));
        }
    }
    let after = after.join("\n");
    if !after.trim().is_empty() {
        out = format!("{}\n\n{}", out.trim_end(), after.trim());
    }
    let out = out.trim();
    if out.is_empty() {
        String::new()
    } else {
        format!("{out}\n")
    }
}

/// `text` with the settings for all models, and how many of them may be loaded, replaced.
pub fn with_all_models(text: &str, models_max: Option<u32>, settings: &Settings) -> String {
    let mut section = settings.clone();
    if let Some(max) = models_max {
        section.insert(MODELS_MAX.into(), max.to_string());
    }
    with_section(text, ALL_MODELS, &section)
}

pub fn path(config: &Config) -> PathBuf {
    Path::new(&config.models_dir).join(FILE_NAME)
}

/// The settings file, empty when there is none.
pub fn read(config: &Config) -> String {
    std::fs::read_to_string(path(config)).unwrap_or_default()
}

pub fn write(config: &Config, text: &str) -> std::io::Result<()> {
    let path = path(config);
    if text.is_empty() {
        return match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let tmp = path.with_extension("ini.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)
}

/// Whether the engine in this image knows the option. `flags` are those of its `--help`; an
/// option it does not know would keep it from starting.
pub fn supported(key: &str, flags: Option<&HashSet<String>>) -> bool {
    flags.is_none_or(|f| f.contains(&format!("--{key}")))
}

/// An option as the dashboard shows it.
#[derive(Serialize)]
pub struct OptionInfo {
    key: &'static str,
    flags: Vec<String>,
    kind: &'static str,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    choices: &'static [&'static str],
    help: &'static str,
}

pub fn options(flags: Option<&HashSet<String>>) -> Vec<OptionInfo> {
    OPTIONS
        .iter()
        .filter(|o| supported(o.key, flags))
        .map(|o| OptionInfo {
            key: o.key,
            flags: std::iter::once(&o.key)
                .chain(o.aliases)
                .map(|n| {
                    // llama.cpp writes one dash before short names only, all up to five letters
                    // and without a dash inside.
                    let short = *n != o.key && n.len() <= 5 && !n.contains('-');
                    format!("{}{n}", if short { "-" } else { "--" })
                })
                .collect(),
            kind: match o.kind {
                Kind::Int(_) => "int",
                Kind::Float => "float",
                Kind::Bool => "bool",
                Kind::Flag => "flag",
                Kind::Choice(_) => "choice",
                Kind::Text => "text",
            },
            choices: match o.kind {
                Kind::Choice(all) => all,
                _ => &[],
            },
            help: o.help,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, &str)]) -> Settings {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn flags_become_settings() {
        assert_eq!(
            parse_flags(
                "-c 8192 -ncmoe 20 --moe-cache-mib=4096 -ngl -1 --no-jinja -nkvo \\\n --swa-full \
                 --chat-template-kwargs '{\"enable_thinking\": false}' -ot a=CPU -ot b=CPU"
            )
            .unwrap(),
            map(&[
                ("ctx-size", "8192"),
                ("n-cpu-moe", "20"),
                ("moe-cache-mib", "4096"),
                ("n-gpu-layers", "-1"),
                ("jinja", "false"),
                ("kv-offload", "false"),
                ("swa-full", "true"),
                ("chat-template-kwargs", "{\"enable_thinking\": false}"),
                ("override-tensor", "a=CPU,b=CPU"),
            ])
        );
        for bad in [
            "8192",
            "-c",
            "-c -ngl 3",
            "-c many",
            "-c -5",
            "--flash-attn maybe",
            "--temp 'x",
            "--top-p NaN",
            "--chat-template-kwargs nope",
            "--device a;b",
        ] {
            assert!(parse_flags(bad).is_err(), "{bad} should be refused");
        }
    }

    #[test]
    fn nothing_that_leaks_conversations_can_be_set() {
        for bad in [
            "slots",
            "slot-save-path",
            "log-prompts-dir",
            "log-file",
            "verbose",
            "v",
            "tools",
            "connect",
            "host",
            "port",
            "api-key",
            "media-path",
            "metrics",
            "props",
            "webui",
            "model",
            "m",
            "mmproj",
            "alias",
            "lora",
            "models-dir",
            "LLAMA_ARG_ENDPOINT_SLOTS",
            "no-slots",
            "no-swa-full",
        ] {
            assert!(setting(bad, "1").is_err(), "{bad} should be refused");
            let file = parse_file(&format!("[*]\n{bad} = 1\n[m]\n{bad} = 1\n"));
            assert_eq!(file.problems.len(), 2, "{bad}");
            assert!(file.all.is_empty() && file.models["m"].is_empty());
        }
    }

    const FILE: &str = "version = 1\n; mine\n[*]\nmodels-max = 1\nngl = 99 ; all of it\n\n\
        [Qwen4-35B-A3B-Q4_K_M]\n# heavy debugging\nc = 32768\nncmoe = 20\n\n\
        [gemma-4-12b.gguf]\nLLAMA_ARG_CTX_SIZE = 16384\n";

    #[test]
    fn file_has_settings_per_model() {
        let file = parse_file(FILE);
        assert_eq!(file.problems, Vec::<String>::new());
        assert_eq!(file.models_max, Some(1));
        assert_eq!(file.all, map(&[("n-gpu-layers", "99")]));
        assert_eq!(
            file.models["Qwen4-35B-A3B-Q4_K_M"],
            map(&[("ctx-size", "32768"), ("n-cpu-moe", "20")])
        );
        assert_eq!(file.models["gemma-4-12b"], map(&[("ctx-size", "16384")]));
        let bad = parse_file("c = 1\n[a]\nmodels-max = 2\nwhat\nc = x\n[*]\nmodels-max = 0\n");
        assert_eq!(bad.problems.len(), 5, "{:?}", bad.problems);
        assert!(bad.problems[3].starts_with("line 5: ctx-size"));
    }

    #[test]
    fn editing_one_model_leaves_the_rest_of_the_file_alone() {
        let text = with_section(
            FILE,
            "Qwen4-35B-A3B-Q4_K_M.gguf",
            &map(&[("ctx-size", "4096")]),
        );
        assert_eq!(
            text,
            "version = 1\n; mine\n[*]\nmodels-max = 1\nngl = 99 ; all of it\n\n\
             [Qwen4-35B-A3B-Q4_K_M]\n# heavy debugging\nctx-size = 4096\n\n\
             [gemma-4-12b.gguf]\nLLAMA_ARG_CTX_SIZE = 16384\n"
        );
        let text = with_section(&text, "gemma-4-12b", &Settings::new());
        assert!(!text.contains("gemma") && text.ends_with("ctx-size = 4096\n"));
        let text = with_all_models(&text, Some(2), &Settings::new());
        assert_eq!(parse_file(&text).models_max, Some(2));
        assert!(parse_file(&text).all.is_empty() && text.contains("; mine"));
        assert_eq!(
            with_section("", "a.gguf", &map(&[("seed", "1")])),
            "[a]\nseed = 1\n"
        );
        assert_eq!(with_section("[a]\nseed = 1\n", "a", &Settings::new()), "");
    }

    #[test]
    fn names_are_unique() {
        let mut seen = HashSet::new();
        for o in OPTIONS {
            for n in std::iter::once(&o.key).chain(o.aliases) {
                assert!(seen.insert(*n), "{n} twice");
            }
        }
    }
}
