use crate::jit::GatewayContext;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use bibulm_core::{LoadConfig, ReasoningEffort, ReasoningFormat, SamplingParams};
use bibulm_link::RemoteModelSummary;
use bibulm_models::LocalModelEntry;
use bibulm_runtime::LoadedModelInfo;
use chrono::Utc;
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

const DEFAULT_OUTPUT_LIMIT_CAP: u32 = 32_768;

/// Resolved capabilities and runtime limits shared across `/bibulm/models` and Link summaries.
#[derive(Debug, Clone)]
pub(crate) struct ModelCapabilitySummary {
    pub context_length: u32,
    pub native_context_length: Option<u32>,
    pub max_output_tokens: u32,
    pub is_embedding: bool,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub supports_reasoning: bool,
    pub supports_reasoning_effort: bool,
    pub supports_enable_thinking: bool,
    pub reasoning_field: Option<String>,
}

/// Resolves effective runtime limits and capabilities from an optional active/preset `LoadConfig`
/// and optional GGUF `LocalModelEntry`.
pub(crate) fn summarize_local_capabilities(
    load_cfg: Option<&LoadConfig>,
    local: Option<&LocalModelEntry>,
    global_default_max_tokens: Option<u32>,
) -> ModelCapabilitySummary {
    let native_context_length = local.and_then(|l| l.max_context_length);
    let default_ctx = LoadConfig::default().ctx_size;
    let context_length = match load_cfg {
        Some(cfg) => cfg.ctx_size,
        None => native_context_length.map_or(default_ctx, |max_ctx| default_ctx.min(max_ctx)),
    }
    .max(1);

    let default_sampling_max = SamplingParams::default().max_tokens;
    let custom_max_output = load_cfg
        .and_then(|c| c.sampling_defaults.as_ref())
        .and_then(|s| s.max_tokens)
        .filter(|&v| Some(v) != default_sampling_max)
        .or_else(|| global_default_max_tokens.filter(|&v| Some(v) != default_sampling_max));

    let max_output_tokens = custom_max_output
        .unwrap_or_else(|| context_length.min(DEFAULT_OUTPUT_LIMIT_CAP))
        .clamp(1, context_length);

    let is_embedding =
        load_cfg.is_some_and(|c| c.embeddings) || local.is_some_and(|l| l.is_embedding);

    let supports_tools = !is_embedding
        && local.is_some_and(|l| l.supports_tools)
        && load_cfg.is_none_or(|c| c.jinja);

    let supports_vision = !is_embedding
        && match load_cfg {
            Some(c) => c.enable_vision && c.mmproj_path.is_some(),
            None => local.is_some_and(|l| l.supports_vision),
        };

    let reasoning_disabled = load_cfg.is_some_and(|c| {
        c.reasoning.enable_thinking == Some(false)
            || c.reasoning.budget == Some(0)
            || c.reasoning.effort == ReasoningEffort::Off
    });
    let reasoning_enabled_by_cfg = load_cfg.is_some_and(|c| {
        c.reasoning.enable_thinking == Some(true)
            || c.reasoning.budget.is_some_and(|b| b != 0)
            || !matches!(
                c.reasoning.effort,
                ReasoningEffort::Default | ReasoningEffort::Off
            )
    });

    let supports_reasoning = !is_embedding
        && !reasoning_disabled
        && (local.is_some_and(|l| l.supports_reasoning) || reasoning_enabled_by_cfg);

    let supports_reasoning_effort =
        supports_reasoning && local.is_some_and(|l| l.supports_reasoning_effort);
    let supports_enable_thinking =
        supports_reasoning && local.is_some_and(|l| l.supports_enable_thinking);

    let reasoning_field = if supports_reasoning
        && load_cfg.is_none_or(|c| c.reasoning.format != ReasoningFormat::None)
    {
        Some("reasoning_content".to_string())
    } else {
        None
    };

    ModelCapabilitySummary {
        context_length,
        native_context_length,
        max_output_tokens,
        is_embedding,
        supports_tools,
        supports_vision,
        supports_reasoning,
        supports_reasoning_effort,
        supports_enable_thinking,
        reasoning_field,
    }
}

/// Finds the matching `LocalModelEntry` for a loaded instance.
pub(crate) fn find_matching_local<'a>(
    loaded: &LoadedModelInfo,
    locals: &'a [LocalModelEntry],
) -> Option<&'a LocalModelEntry> {
    locals.iter().find(|l| {
        l.id == loaded.model_id
            || loaded.alias.as_deref() == Some(l.id.as_str())
            || l.path == loaded.load_config.model_path
    })
}

struct BibulmModelSpec {
    id: String,
    name: String,
    owned_by: String,
    loaded: bool,
    remote: bool,
    placement: Option<Value>,
    peer_slug: Option<String>,
    peer_name: Option<String>,
    family: Option<String>,
    quantization: Option<String>,
    architecture: Option<String>,
    parameter_count: Option<u64>,
    size_bytes: Option<u64>,
    caps: ModelCapabilitySummary,
}

impl BibulmModelSpec {
    fn from_loaded(
        loaded: &LoadedModelInfo,
        local: Option<&LocalModelEntry>,
        global_default_max_tokens: Option<u32>,
    ) -> Self {
        let id = loaded
            .alias
            .clone()
            .unwrap_or_else(|| loaded.model_id.clone());
        let caps = summarize_local_capabilities(
            Some(&loaded.load_config),
            local,
            global_default_max_tokens,
        );
        let architecture = local.and_then(|l| l.architecture.clone());
        Self {
            id,
            name: loaded.display_name.clone(),
            owned_by: "bibulm".to_string(),
            loaded: true,
            remote: false,
            placement: serde_json::to_value(loaded.placement_status).ok(),
            peer_slug: None,
            peer_name: None,
            family: architecture.clone(),
            quantization: local.and_then(|l| l.quantization.clone()),
            architecture,
            parameter_count: local.and_then(|l| l.parameter_count),
            size_bytes: local.map(|l| l.size_bytes).filter(|&b| b > 0),
            caps,
        }
    }

    fn from_local(
        local: &LocalModelEntry,
        preset: Option<&LoadConfig>,
        global_default_max_tokens: Option<u32>,
    ) -> Self {
        let caps = summarize_local_capabilities(preset, Some(local), global_default_max_tokens);
        Self {
            id: local.id.clone(),
            name: local.display_name.clone(),
            owned_by: "bibulm".to_string(),
            loaded: false,
            remote: false,
            placement: None,
            peer_slug: None,
            peer_name: None,
            family: local.architecture.clone(),
            quantization: local.quantization.clone(),
            architecture: local.architecture.clone(),
            parameter_count: local.parameter_count,
            size_bytes: (local.size_bytes > 0).then_some(local.size_bytes),
            caps,
        }
    }

    fn from_remote(
        rm: &RemoteModelSummary,
        peer_slug: &str,
        peer_name: &str,
        loaded: bool,
    ) -> Self {
        let qualified = format!("{peer_slug}/{}", rm.id);
        let default_ctx = LoadConfig::default().ctx_size;
        let context_length = rm
            .configured_context_length
            .or_else(|| {
                if loaded {
                    rm.max_context_length
                } else {
                    rm.max_context_length.map(|m| default_ctx.min(m))
                }
            })
            .unwrap_or(default_ctx)
            .max(1);
        let max_output_tokens = rm
            .configured_max_output_tokens
            .unwrap_or_else(|| context_length.min(DEFAULT_OUTPUT_LIMIT_CAP))
            .clamp(1, context_length);
        let reasoning_field = rm.reasoning_field.clone().or_else(|| {
            if rm.supports_reasoning && !rm.is_embedding {
                Some("reasoning_content".to_string())
            } else {
                None
            }
        });
        Self {
            id: qualified,
            name: format!("{} ({peer_name})", rm.display_name),
            owned_by: format!("bibulm-link:{peer_name}"),
            loaded,
            remote: true,
            placement: rm.placement_status.as_ref().map(|p| json!(p)),
            peer_slug: Some(peer_slug.to_string()),
            peer_name: Some(peer_name.to_string()),
            family: rm.architecture.clone(),
            quantization: rm.quantization.clone(),
            architecture: rm.architecture.clone(),
            parameter_count: None,
            size_bytes: (rm.size_bytes > 0).then_some(rm.size_bytes),
            caps: ModelCapabilitySummary {
                context_length,
                native_context_length: rm.max_context_length,
                max_output_tokens,
                is_embedding: rm.is_embedding,
                supports_tools: rm.supports_tools && !rm.is_embedding,
                supports_vision: rm.supports_vision && !rm.is_embedding,
                supports_reasoning: rm.supports_reasoning && !rm.is_embedding,
                supports_reasoning_effort: rm.supports_reasoning_effort
                    && rm.supports_reasoning
                    && !rm.is_embedding,
                supports_enable_thinking: rm.supports_enable_thinking
                    && rm.supports_reasoning
                    && !rm.is_embedding,
                reasoning_field,
            },
        }
    }

    fn to_json(&self, created: i64) -> Value {
        let model_type = if self.caps.is_embedding {
            "embedding"
        } else {
            "chat"
        };
        let mut input_modalities = vec!["text"];
        if self.caps.supports_vision {
            input_modalities.push("image");
        }
        let output_modalities = vec!["text"];

        let supported_parameters: Vec<&'static str> = if self.caps.is_embedding {
            Vec::new()
        } else {
            let mut params = vec![
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "max_tokens",
                "max_completion_tokens",
                "stop",
                "response_format",
                "structured_outputs",
            ];
            if self.caps.supports_tools {
                params.push("tools");
                params.push("tool_choice");
            }
            if self.caps.supports_reasoning {
                params.push("reasoning");
            }
            if self.caps.supports_reasoning_effort {
                params.push("reasoning_effort");
            }
            params
        };

        // OpenCode V1 schema (`provider.<id>.models.<modelId>`, additionalProperties: false)
        let mut v1 = Map::new();
        v1.insert("id".into(), json!(self.id));
        v1.insert("name".into(), json!(self.name));
        if let Some(ref fam) = self.family {
            v1.insert("family".into(), json!(fam));
        }
        v1.insert("attachment".into(), json!(self.caps.supports_vision));
        v1.insert("reasoning".into(), json!(self.caps.supports_reasoning));
        v1.insert("temperature".into(), json!(!self.caps.is_embedding));
        v1.insert("tool_call".into(), json!(self.caps.supports_tools));
        if let Some(ref rf) = self.caps.reasoning_field {
            v1.insert("interleaved".into(), json!({ "field": rf }));
        }
        v1.insert(
            "cost".into(),
            json!({
                "input": 0.0,
                "output": 0.0,
                "cache_read": 0.0,
                "cache_write": 0.0
            }),
        );
        v1.insert(
            "limit".into(),
            json!({
                "context": self.caps.context_length,
                "output": self.caps.max_output_tokens
            }),
        );
        v1.insert(
            "modalities".into(),
            json!({
                "input": input_modalities,
                "output": output_modalities
            }),
        );
        v1.insert("status".into(), json!("active"));

        // OpenCode V2 schema (`providers.<id>.models.<modelId>`, additionalProperties: false)
        let mut v2_reasoning = Map::new();
        v2_reasoning.insert("supported".into(), json!(self.caps.supports_reasoning));
        if self.caps.supports_reasoning {
            if self.caps.supports_enable_thinking || self.caps.supports_reasoning_effort {
                v2_reasoning.insert("toggle".into(), json!(true));
            }
            if self.caps.supports_reasoning_effort {
                v2_reasoning.insert("effort".into(), json!(["low", "medium", "high"]));
            }
        }

        let mut v2_compat = Map::new();
        if let Some(ref rf) = self.caps.reasoning_field {
            v2_compat.insert("reasoningField".into(), json!(rf));
        }
        v2_compat.insert("maxTokensField".into(), json!("max_tokens"));
        v2_compat.insert("streamUsage".into(), json!(true));

        let mut v2 = Map::new();
        v2.insert("modelID".into(), json!(self.id));
        v2.insert("name".into(), json!(self.name));
        v2.insert("type".into(), json!(model_type));
        if let Some(ref fam) = self.family {
            v2.insert("family".into(), json!(fam));
        }
        v2.insert(
            "capabilities".into(),
            json!({
                "tools": self.caps.supports_tools,
                "input": input_modalities,
                "output": output_modalities,
                "temperature": !self.caps.is_embedding,
                "reasoning": Value::Object(v2_reasoning)
            }),
        );
        v2.insert("compatibility".into(), Value::Object(v2_compat));
        v2.insert(
            "cost".into(),
            json!({
                "input": 0.0,
                "output": 0.0,
                "cache": {
                    "read": 0.0,
                    "write": 0.0
                }
            }),
        );
        v2.insert(
            "limit".into(),
            json!({
                "context": self.caps.context_length,
                "output": self.caps.max_output_tokens
            }),
        );

        let mut item = Map::new();
        item.insert("id".into(), json!(self.id));
        item.insert("object".into(), json!("model"));
        item.insert("created".into(), json!(created));
        item.insert("owned_by".into(), json!(self.owned_by));
        item.insert("name".into(), json!(self.name));
        if let Some(ref fam) = self.family {
            item.insert("family".into(), json!(fam));
        }
        item.insert("type".into(), json!(model_type));
        item.insert("status".into(), json!("active"));
        item.insert("loaded".into(), json!(self.loaded));
        item.insert("remote".into(), json!(self.remote));
        if let Some(ref p) = self.placement {
            item.insert("placement".into(), p.clone());
        }
        if let Some(ref slug) = self.peer_slug {
            item.insert("peer_slug".into(), json!(slug));
        }
        if let Some(ref pname) = self.peer_name {
            item.insert("peer_name".into(), json!(pname));
        }
        if let Some(ref q) = self.quantization {
            item.insert("quantization".into(), json!(q));
        }
        if let Some(ref arch) = self.architecture {
            item.insert("architecture".into(), json!(arch));
        }
        if let Some(params) = self.parameter_count {
            item.insert("parameter_count".into(), json!(params));
        }
        if let Some(bytes) = self.size_bytes {
            item.insert("size_bytes".into(), json!(bytes));
        }
        item.insert("context_length".into(), json!(self.caps.context_length));
        item.insert("context_window".into(), json!(self.caps.context_length));
        item.insert("max_model_len".into(), json!(self.caps.context_length));
        if let Some(native_ctx) = self.caps.native_context_length {
            item.insert("native_context_length".into(), json!(native_ctx));
        }
        item.insert("max_output_tokens".into(), json!(self.caps.max_output_tokens));
        item.insert(
            "max_completion_tokens".into(),
            json!(self.caps.max_output_tokens),
        );
        item.insert("input_cost".into(), json!(0.0));
        item.insert("output_cost".into(), json!(0.0));
        item.insert(
            "limit".into(),
            json!({
                "context": self.caps.context_length,
                "output": self.caps.max_output_tokens
            }),
        );
        item.insert(
            "cost".into(),
            json!({
                "input": 0.0,
                "output": 0.0,
                "cache_read": 0.0,
                "cache_write": 0.0
            }),
        );
        item.insert(
            "modalities".into(),
            json!({
                "input": input_modalities,
                "output": output_modalities
            }),
        );
        item.insert(
            "capabilities".into(),
            json!({
                "function_calling": self.caps.supports_tools,
                "tool_choice": self.caps.supports_tools,
                "reasoning": self.caps.supports_reasoning,
                "vision": self.caps.supports_vision,
                "temperature": !self.caps.is_embedding,
                "structured_output": !self.caps.is_embedding,
                "embeddings": self.caps.is_embedding
            }),
        );
        item.insert("supported_parameters".into(), json!(supported_parameters));
        item.insert(
            "opencode".into(),
            json!({
                "v1": Value::Object(v1),
                "v2": Value::Object(v2)
            }),
        );

        Value::Object(item)
    }
}

/// Builds the `/bibulm/models` response payload with full OpenCode-compatible metadata.
pub(crate) async fn list_bibulm_models_handler(
    ctx: Arc<GatewayContext>,
    headers: HeaderMap,
) -> Response {
    let is_link_inbound = crate::router::is_inbound_peer_request(&ctx, &headers);
    let loaded = ctx.supervisor.list_loaded().await;
    let locals = ctx.cached_local_models().await;
    let presets: HashMap<String, LoadConfig> = ctx.db.list_model_presets().unwrap_or_default();
    let settings = ctx.settings.read().await.clone();
    let global_max_tokens = settings.default_sampling.max_tokens;
    let now = Utc::now().timestamp();

    let mut seen = BTreeSet::new();
    let mut data = Vec::new();

    for m in &loaded {
        let matched_local = find_matching_local(m, &locals);
        let spec = BibulmModelSpec::from_loaded(m, matched_local, global_max_tokens);
        if seen.insert(spec.id.clone()) {
            data.push(spec.to_json(now));
        }
    }

    if settings.server.jit_loading {
        for local in &locals {
            if seen.insert(local.id.clone()) {
                let preset = presets.get(&local.id);
                let spec = BibulmModelSpec::from_local(local, preset, global_max_tokens);
                data.push(spec.to_json(now));
            }
        }
    }

    if !is_link_inbound
        && settings.link.expose_remote_in_openai_api
        && let Some(link) = ctx.link.as_ref()
    {
        for peer in link.peers().await {
            if !peer.online || !peer.expose_local_models {
                continue;
            }
            for rm in &peer.loaded_models {
                let spec = BibulmModelSpec::from_remote(rm, &peer.slug, &peer.device_name, true);
                if seen.insert(spec.id.clone()) {
                    data.push(spec.to_json(now));
                }
            }
            if peer.allow_remote_load {
                for rm in &peer.available_models {
                    let spec =
                        BibulmModelSpec::from_remote(rm, &peer.slug, &peer.device_name, false);
                    if seen.insert(spec.id.clone()) {
                        data.push(spec.to_json(now));
                    }
                }
            }
        }
    }

    axum::Json(json!({
        "object": "list",
        "provider": "bibulm",
        "data": data
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::build_router;
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode, header};
    use bibulm_core::{AppSettings, Database};
    use bibulm_runtime::ModelSupervisor;
    use std::path::PathBuf;
    use std::time::Instant;
    use tokio::sync::RwLock;
    use tower::Service;

    fn sample_local_model(id: &str) -> LocalModelEntry {
        LocalModelEntry {
            id: id.to_string(),
            display_name: "Qwen3 Coder 30B".to_string(),
            path: PathBuf::from(format!("C:/models/{id}.gguf")),
            source: None,
            shard_count: 1,
            mmproj_path: Some(PathBuf::from("C:/models/mmproj-qwen3.gguf")),
            mmproj_size_bytes: Some(500_000_000),
            ple_path: None,
            ple_size_bytes: None,
            size_bytes: 18_500_000_000,
            architecture: Some("qwen3moe".to_string()),
            quantization: Some("Q4_K_M".to_string()),
            parameter_count: Some(30_532_122_624),
            is_moe: true,
            expert_count: Some(128),
            expert_used_count: Some(8),
            routed_expert_layers: 48,
            has_mtp: false,
            mtp_layer_count: 0,
            mtp_bytes: 0,
            layer_count: Some(48),
            head_count: Some(32),
            head_count_kv: Some(4),
            max_context_length: Some(262_144),
            supports_reasoning: true,
            supports_reasoning_effort: true,
            supports_enable_thinking: true,
            supports_tools: true,
            supports_vision: true,
            is_embedding: false,
            has_chat_template: true,
            chat_template_preview: None,
            gguf: None,
        }
    }

    #[test]
    fn unloaded_model_uses_jit_default_ctx_and_caps_output_limit() {
        let local = sample_local_model("qwen3-coder-30b");
        let caps = summarize_local_capabilities(None, Some(&local), Some(1024));
        assert_eq!(caps.context_length, 8192);
        assert_eq!(caps.native_context_length, Some(262_144));
        assert_eq!(caps.max_output_tokens, 8192);
        assert!(caps.supports_tools);
        assert!(caps.supports_vision);
        assert!(caps.supports_reasoning);
        assert!(caps.supports_reasoning_effort);
        assert!(caps.supports_enable_thinking);
        assert_eq!(caps.reasoning_field.as_deref(), Some("reasoning_content"));
        assert!(!caps.is_embedding);
    }

    #[test]
    fn preset_overrides_ctx_output_vision_and_reasoning() {
        let local = sample_local_model("qwen3-coder-30b");
        let mut preset = LoadConfig::new(&local.path);
        preset.ctx_size = 65_536;
        preset.enable_vision = false;
        preset.mmproj_path = local.mmproj_path.clone();
        preset.reasoning.enable_thinking = Some(false);
        let sampling = SamplingParams {
            max_tokens: Some(16_384),
            ..Default::default()
        };
        preset.sampling_defaults = Some(sampling);

        let caps = summarize_local_capabilities(Some(&preset), Some(&local), Some(1024));
        assert_eq!(caps.context_length, 65_536);
        assert_eq!(caps.max_output_tokens, 16_384);
        assert!(!caps.supports_vision);
        assert!(!caps.supports_reasoning);
        assert_eq!(caps.reasoning_field, None);

        // When reasoning is on with ReasoningFormat::None, reasoning_field is omitted.
        preset.reasoning.enable_thinking = Some(true);
        preset.reasoning.format = ReasoningFormat::None;
        preset.sampling_defaults = None;
        let caps_inline = summarize_local_capabilities(Some(&preset), Some(&local), Some(1024));
        assert_eq!(caps_inline.max_output_tokens, 32_768);
        assert!(caps_inline.supports_reasoning);
        assert_eq!(caps_inline.reasoning_field, None);
    }

    #[test]
    fn embedding_model_disables_chat_capabilities_and_sets_embedding_type() {
        let mut local = sample_local_model("nomic-embed-text");
        local.is_embedding = true;
        local.supports_tools = false;
        local.supports_reasoning = false;
        local.supports_reasoning_effort = false;
        local.supports_enable_thinking = false;
        local.supports_vision = false;
        local.mmproj_path = None;
        local.max_context_length = Some(8192);

        let spec = BibulmModelSpec::from_local(&local, None, None);
        let v = spec.to_json(1_700_000_000);
        assert_eq!(v["type"], "embedding");
        assert_eq!(v["capabilities"]["embeddings"], true);
        assert_eq!(v["capabilities"]["function_calling"], false);
        assert_eq!(v["capabilities"]["temperature"], false);
        assert_eq!(v["supported_parameters"], json!([]));
        assert_eq!(v["opencode"]["v2"]["type"], "embedding");
        assert_eq!(v["opencode"]["v2"]["capabilities"]["reasoning"]["supported"], false);
        assert_eq!(v["opencode"]["v2"]["capabilities"]["tools"], false);
    }

    #[test]
    fn remote_model_serialization_emits_v1_and_v2_opencode_shapes() {
        let rm = RemoteModelSummary {
            id: "gemma-4-26b".to_string(),
            display_name: "Gemma 4 26B".to_string(),
            loaded: true,
            quantization: Some("Q4_K_M".to_string()),
            architecture: Some("gemma4".to_string()),
            size_bytes: 15_000_000_000,
            max_context_length: Some(131_072),
            supports_vision: true,
            supports_reasoning: true,
            supports_tools: true,
            supports_reasoning_effort: true,
            supports_enable_thinking: true,
            is_embedding: false,
            configured_context_length: Some(65_536),
            configured_max_output_tokens: Some(32_768),
            reasoning_field: Some("reasoning_content".to_string()),
            placement_status: Some("gpu_only".to_string()),
        };

        let spec = BibulmModelSpec::from_remote(&rm, "workstation", "Workstation", true);
        let v = spec.to_json(1_700_000_000);
        assert_eq!(v["id"], "workstation/gemma-4-26b");
        assert_eq!(v["remote"], true);
        assert_eq!(v["loaded"], true);
        assert_eq!(v["peer_slug"], "workstation");
        assert_eq!(v["context_length"], 65_536);
        assert_eq!(v["native_context_length"], 131_072);
        assert_eq!(v["max_output_tokens"], 32_768);
        assert_eq!(v["modalities"]["input"], json!(["text", "image"]));

        // OpenCode V1 checks
        assert_eq!(v["opencode"]["v1"]["attachment"], true);
        assert_eq!(v["opencode"]["v1"]["tool_call"], true);
        assert_eq!(v["opencode"]["v1"]["reasoning"], true);
        assert_eq!(
            v["opencode"]["v1"]["interleaved"],
            json!({ "field": "reasoning_content" })
        );
        assert_eq!(
            v["opencode"]["v1"]["limit"],
            json!({ "context": 65_536, "output": 32_768 })
        );

        // OpenCode V2 checks
        assert_eq!(v["opencode"]["v2"]["modelID"], "workstation/gemma-4-26b");
        assert_eq!(v["opencode"]["v2"]["type"], "chat");
        assert_eq!(
            v["opencode"]["v2"]["capabilities"]["input"],
            json!(["text", "image"])
        );
        assert_eq!(
            v["opencode"]["v2"]["capabilities"]["reasoning"],
            json!({
                "supported": true,
                "toggle": true,
                "effort": ["low", "medium", "high"]
            })
        );
        assert_eq!(
            v["opencode"]["v2"]["compatibility"],
            json!({
                "reasoningField": "reasoning_content",
                "maxTokensField": "max_tokens",
                "streamUsage": true
            })
        );
    }

    #[tokio::test]
    async fn bibulm_models_route_enforces_auth_and_returns_enriched_models() {
        let db = Database::open_in_memory().unwrap();
        let token = db.create_api_token("opencode-key").unwrap();

        let local = sample_local_model("qwen3-coder-30b");
        let mut preset = LoadConfig::new(&local.path);
        preset.ctx_size = 131_072;
        preset.mmproj_path = local.mmproj_path.clone();
        db.save_model_preset(&local.id, &preset).unwrap();

        let mut settings = AppSettings {
            models_dirs: vec![],
            auto_discover_external_models: false,
            ..Default::default()
        };
        settings.server.require_auth = true;
        settings.server.jit_loading = true;

        let supervisor = Arc::new(ModelSupervisor::new());
        let ctx = GatewayContext::new(db, supervisor, Arc::new(RwLock::new(settings)));
        *ctx.models_cache.write().await = Some((Instant::now(), vec![], false, vec![local]));
        let mut app = build_router(ctx);

        // 1. Unauthenticated request -> 401
        let unauth_req = Request::builder()
            .uri("/bibulm/models")
            .body(Body::empty())
            .unwrap();
        std::future::poll_fn(|cx| <axum::Router as Service<Request<Body>>>::poll_ready(&mut app, cx))
            .await
            .unwrap();
        let unauth_resp = <axum::Router as Service<Request<Body>>>::call(&mut app, unauth_req)
            .await
            .unwrap();
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

        // 2. Authenticated request -> 200 with enriched model data
        let auth_req = Request::builder()
            .uri("/bibulm/models")
            .header(header::AUTHORIZATION, format!("Bearer {}", token.token))
            .body(Body::empty())
            .unwrap();
        std::future::poll_fn(|cx| <axum::Router as Service<Request<Body>>>::poll_ready(&mut app, cx))
            .await
            .unwrap();
        let ok_resp = <axum::Router as Service<Request<Body>>>::call(&mut app, auth_req)
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);

        let body = to_bytes(ok_resp.into_body(), 1024 * 1024).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["provider"], "bibulm");
        let models = json["data"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m["id"], "qwen3-coder-30b");
        assert_eq!(m["context_length"], 131_072);
        assert_eq!(m["native_context_length"], 262_144);
        assert_eq!(m["max_output_tokens"], 32_768);
        assert_eq!(m["opencode"]["v1"]["limit"]["context"], 131_072);
        assert_eq!(m["opencode"]["v1"]["limit"]["output"], 32_768);
        assert_eq!(m["opencode"]["v2"]["limit"]["context"], 131_072);
        assert_eq!(m["opencode"]["v2"]["limit"]["output"], 32_768);
        assert_eq!(m["opencode"]["v2"]["capabilities"]["tools"], true);
        assert_eq!(
            m["opencode"]["v2"]["capabilities"]["input"],
            json!(["text", "image"])
        );
    }
}

