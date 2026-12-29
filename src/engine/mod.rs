mod llama;

pub use llama::{spawn_child_reaper, spawn_supervisor, LlamaEngine, LlamaMode};

/// The cell runs exactly one engine: llama.cpp `llama-server`.
pub type EngineHandle = LlamaEngine;
