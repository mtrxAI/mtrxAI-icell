mod llama;

pub use llama::{
    default_settings, models_max, spawn_child_reaper, spawn_supervisor, supported_flags,
    LlamaEngine,
};

/// The cell runs exactly one engine: llama.cpp `llama-server`.
pub type EngineHandle = LlamaEngine;
