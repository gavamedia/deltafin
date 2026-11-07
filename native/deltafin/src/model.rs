//! Strict native ownership of the target-model architecture contract.
//!
//! The Python runtime currently imports executable model code just to discover
//! these fields.  The native process reads inert JSON, validates every
//! performance-critical K3 dimension, and fails closed before opening any
//! weight payload.  A different model can never be mistaken for the full K3
//! target merely because some tensor names happen to match.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde_json::{Map, Value};

use crate::error::{DeltafinError, Result};
use crate::k3_source::{TargetModel, TargetSource};
use crate::quality::K3_ROUTED_EXPERTS;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const K3_MLA_LAYERS_ONE_BASED: [usize; 24] = [
    4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93,
];

/// Kimi K3.1 Pro's DeepSeek Sparse Attention indexer on the full-attention
/// layers, as pinned by its `text_config.dsa_config`.
///
/// The indexer only selects which earlier positions each query's MLA attends
/// to: the `index_topk` highest-scoring ones.  While a context holds at most
/// `index_topk` positions the selection is every position, so dense MLA is the
/// exact computation; vLLM's reference K3.1 path takes the same dense route
/// (`_use_dense_mha_prefill`: `seq_len <= topk`).  Deltafin does not implement
/// the indexer yet, so a DSA target is admitted only within that bound.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct DsaSpec {
    pub index_topk: usize,
    pub index_head_dim: usize,
    pub index_num_heads: usize,
}

impl DsaSpec {
    /// Longest context (prompt plus generated tokens) for which sparse
    /// attention selects every position and therefore equals dense MLA.
    pub fn dense_equivalent_context_tokens(self) -> usize {
        self.index_topk
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LayerKind {
    Kda,
    Mla,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ModelSpec {
    /// Which pinned checkpoint this config describes.
    pub target: TargetModel,
    /// Present exactly for targets whose full-attention layers use DSA.
    pub dsa: Option<DsaSpec>,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_token: usize,
    pub num_shared_experts: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_heads: usize,
    pub short_conv_kernel_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub attn_res_block_size: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub value_head_dim: usize,
    pub first_k_dense_replace: usize,
    pub moe_layer_frequency: usize,
    pub num_expert_groups: usize,
    pub topk_groups: usize,
    pub layers: Vec<LayerKind>,
}

impl ModelSpec {
    pub fn load_from_root(root: &Path) -> Result<Self> {
        let direct = root.join("config.json");
        let nested = root.join("k3-meta/config.json");
        let path = if direct.is_file() { direct } else { nested };
        Self::load(&path)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let metadata = path
            .metadata()
            .map_err(|error| io_error("inspect", path, error))?;
        if !metadata.is_file() {
            return Err(DeltafinError::new(format!(
                "model config is not a regular file: {}",
                path.display()
            )));
        }
        if metadata.len() > MAX_CONFIG_BYTES {
            return Err(DeltafinError::new(format!(
                "model config exceeds the {}-byte safety limit: {}",
                MAX_CONFIG_BYTES,
                path.display()
            )));
        }
        let file = File::open(path).map_err(|error| io_error("open", path, error))?;
        let mut reader = BufReader::new(file.take(MAX_CONFIG_BYTES + 1));
        let value: Value = serde_json::from_reader(&mut reader).map_err(|error| {
            DeltafinError::new(format!("parse model config {}: {error}", path.display()))
        })?;
        let root = object(&value, "root")?;
        let model_type = field(root, "model_type")?.as_str();
        let target = model_type
            .and_then(TargetSource::for_model_type)
            .ok_or_else(|| {
                DeltafinError::new(format!(
                    "target-model contract mismatch: model_type={model_type:?}, expected \"kimi_k3\" or \"kimi_k31\""
                ))
            })?
            .model;
        require_string(root, "dtype", "bfloat16")?;
        require_bool(root, "tie_word_embeddings", false)?;
        let text = object(field(root, "text_config")?, "text_config")?;
        let bos_token_id = required_usize(root, "bos_token_id")?;
        let eos_token_id = required_usize(root, "eos_token_id")?;
        let pad_token_id = required_usize(root, "pad_token_id")?;
        require_usize(text, "bos_token_id", bos_token_id)?;
        require_usize(text, "eos_token_id", eos_token_id)?;
        require_usize(text, "pad_token_id", pad_token_id)?;
        require_string(text, "model_type", "kimi_linear")?;
        require_string(text, "dtype", "bfloat16")?;
        require_string(text, "hidden_act", "situ")?;
        require_string(text, "moe_router_activation_func", "sigmoid")?;
        require_string(text, "topk_method", "noaux_tc")?;
        require_bool(text, "moe_renormalize", true)?;
        require_bool(text, "latent_moe_use_norm", true)?;
        require_bool(text, "mla_use_nope", true)?;
        require_bool(text, "mla_use_output_gate", true)?;
        require_bool(text, "tie_word_embeddings", false)?;
        require_bool(text, "use_cache", true)?;
        require_bool(text, "use_grouped_topk", true)?;
        require_number(text, "activation_situ_beta", 4.0)?;
        require_number(text, "activation_situ_linear_beta", 25.0)?;
        require_number(text, "rms_norm_eps", 1.0e-5)?;
        require_number(text, "routed_scaling_factor", 1.0)?;
        require_usize(text, "num_nextn_predict_layers", 0)?;

        let linear = object(field(text, "linear_attn_config")?, "linear_attn_config")?;
        require_bool(linear, "use_full_rank_gate", true)?;
        require_number(linear, "gate_lower_bound", -5.0)?;
        let dsa = match target {
            TargetModel::K3 => {
                if text.contains_key("dsa_config") {
                    return Err(DeltafinError::new(
                        "target-model contract mismatch: a kimi_k3 config must not carry dsa_config",
                    ));
                }
                None
            }
            TargetModel::K31Pro => Some(dsa_spec(text, linear)?),
        };

        let quantization = object(
            field(text, "quantization_config")?,
            "text_config.quantization_config",
        )?;
        require_string(quantization, "format", "mxfp4-pack-quantized")?;
        require_string(quantization, "quant_method", "compressed-tensors")?;
        require_string(quantization, "quantization_status", "compressed")?;
        let groups = object(
            field(quantization, "config_groups")?,
            "quantization_config.config_groups",
        )?;
        let group = object(field(groups, "group_0")?, "config_groups.group_0")?;
        require_string(group, "format", "mxfp4-pack-quantized")?;
        let weights = object(field(group, "weights")?, "config_groups.group_0.weights")?;
        require_usize(weights, "group_size", 32)?;
        require_usize(weights, "num_bits", 4)?;
        require_bool(weights, "dynamic", false)?;
        require_bool(weights, "symmetric", true)?;
        require_string(weights, "observer", "minmax")?;
        require_string(weights, "scale_dtype", "torch.uint8")?;
        require_string(weights, "strategy", "group")?;
        require_string(weights, "type", "float")?;

        let spec = Self {
            target,
            dsa,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            hidden_size: required_usize(text, "hidden_size")?,
            intermediate_size: required_usize(text, "intermediate_size")?,
            moe_intermediate_size: required_usize(text, "moe_intermediate_size")?,
            routed_expert_hidden_size: required_usize(text, "routed_expert_hidden_size")?,
            num_hidden_layers: required_usize(text, "num_hidden_layers")?,
            num_experts: required_usize(text, "num_experts")?,
            num_experts_per_token: required_usize(text, "num_experts_per_token")?,
            num_shared_experts: required_usize(text, "num_shared_experts")?,
            num_attention_heads: required_usize(text, "num_attention_heads")?,
            num_key_value_heads: required_usize(text, "num_key_value_heads")?,
            head_dim: required_usize(linear, "head_dim")?,
            linear_num_heads: required_usize(linear, "num_heads")?,
            short_conv_kernel_size: required_usize(linear, "short_conv_kernel_size")?,
            vocab_size: required_usize(text, "vocab_size")?,
            max_position_embeddings: required_usize(text, "max_position_embeddings")?,
            attn_res_block_size: required_usize(text, "attn_res_block_size")?,
            q_lora_rank: required_usize(text, "q_lora_rank")?,
            kv_lora_rank: required_usize(text, "kv_lora_rank")?,
            qk_nope_head_dim: required_usize(text, "qk_nope_head_dim")?,
            qk_rope_head_dim: required_usize(text, "qk_rope_head_dim")?,
            value_head_dim: required_usize(text, "v_head_dim")?,
            first_k_dense_replace: required_usize(text, "first_k_dense_replace")?,
            moe_layer_frequency: required_usize(text, "moe_layer_freq")?,
            num_expert_groups: required_usize(text, "num_expert_group")?,
            topk_groups: required_usize(text, "topk_group")?,
            layers: layer_kinds(linear, required_usize(text, "num_hidden_layers")?)?,
        };
        spec.validate_exact_k3()?;
        Ok(spec)
    }

    pub fn kda_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|kind| **kind == LayerKind::Kda)
            .count()
    }

    pub fn mla_layers(&self) -> usize {
        self.layers.len() - self.kda_layers()
    }

    /// Longest context this target can be computed exactly in, independent
    /// of cache storage: the checkpoint's position limit, further bounded by
    /// the dense-equivalence window of DSA targets.
    pub fn exact_context_tokens(&self) -> usize {
        self.dsa.map_or(self.max_position_embeddings, |dsa| {
            dsa.dense_equivalent_context_tokens()
                .min(self.max_position_embeddings)
        })
    }

    pub(crate) fn validate_exact_k3(&self) -> Result<()> {
        let expected_dsa = match self.target {
            TargetModel::K3 => None,
            TargetModel::K31Pro => Some(K31_DSA),
        };
        if self.dsa != expected_dsa {
            return Err(DeltafinError::new(format!(
                "target-model contract mismatch: dsa={:?}, expected {expected_dsa:?} for {:?}",
                self.dsa, self.target
            )));
        }
        let expected = [
            ("bos_token_id", self.bos_token_id, 163_584),
            ("eos_token_id", self.eos_token_id, 163_586),
            ("pad_token_id", self.pad_token_id, 163_839),
            ("hidden_size", self.hidden_size, 7168),
            ("intermediate_size", self.intermediate_size, 33792),
            ("moe_intermediate_size", self.moe_intermediate_size, 3072),
            (
                "routed_expert_hidden_size",
                self.routed_expert_hidden_size,
                3584,
            ),
            ("num_hidden_layers", self.num_hidden_layers, 93),
            ("num_experts", self.num_experts, 896),
            (
                "num_experts_per_token",
                self.num_experts_per_token,
                usize::from(K3_ROUTED_EXPERTS),
            ),
            ("num_shared_experts", self.num_shared_experts, 2),
            ("num_attention_heads", self.num_attention_heads, 96),
            ("num_key_value_heads", self.num_key_value_heads, 96),
            ("head_dim", self.head_dim, 128),
            ("linear_num_heads", self.linear_num_heads, 96),
            ("short_conv_kernel_size", self.short_conv_kernel_size, 4),
            ("vocab_size", self.vocab_size, 163_840),
            (
                "max_position_embeddings",
                self.max_position_embeddings,
                1_048_576,
            ),
            ("attn_res_block_size", self.attn_res_block_size, 12),
            ("q_lora_rank", self.q_lora_rank, 1536),
            ("kv_lora_rank", self.kv_lora_rank, 512),
            ("qk_nope_head_dim", self.qk_nope_head_dim, 128),
            ("qk_rope_head_dim", self.qk_rope_head_dim, 64),
            ("v_head_dim", self.value_head_dim, 128),
            ("first_k_dense_replace", self.first_k_dense_replace, 1),
            ("moe_layer_freq", self.moe_layer_frequency, 1),
            ("num_expert_group", self.num_expert_groups, 1),
            ("topk_group", self.topk_groups, 1),
        ];
        for (name, actual, wanted) in expected {
            if actual != wanted {
                return Err(DeltafinError::new(format!(
                    "target-model contract mismatch: {name}={actual}, expected full K3 value {wanted}"
                )));
            }
        }
        if self.kda_layers() != 69 || self.mla_layers() != 24 {
            return Err(DeltafinError::new(format!(
                "target-model layer schedule mismatch: {} KDA and {} MLA, expected 69 and 24",
                self.kda_layers(),
                self.mla_layers()
            )));
        }
        for (zero_based, &actual) in self.layers.iter().enumerate() {
            let one_based = zero_based + 1;
            let wanted = if K3_MLA_LAYERS_ONE_BASED.contains(&one_based) {
                LayerKind::Mla
            } else {
                LayerKind::Kda
            };
            if actual != wanted {
                return Err(DeltafinError::new(format!(
                    "target-model layer schedule mismatch: one-based layer {one_based} is {actual:?}, expected {wanted:?}"
                )));
            }
        }
        Ok(())
    }
}

/// The audited Kimi K3.1 Pro indexer geometry.
const K31_DSA: DsaSpec = DsaSpec {
    index_topk: 2048,
    index_head_dim: 128,
    index_num_heads: 32,
};

/// Parse and pin `text_config.dsa_config`.  Every field, including the ones
/// vLLM accepts only for schema parity, must hold its audited K3.1 value: an
/// unknown variant of the indexer must not be mistaken for this one.
fn dsa_spec(text: &Map<String, Value>, linear: &Map<String, Value>) -> Result<DsaSpec> {
    const FIELDS: [&str; 8] = [
        "dsa_layers",
        "index_topk",
        "index_head_dim",
        "index_num_heads",
        "index_rope_dim",
        "index_k_norm_type",
        "index_topk_freq",
        "index_skip_topk_offset",
    ];
    let dsa = object(field(text, "dsa_config")?, "dsa_config")?;
    if let Some(unknown) = dsa.keys().find(|key| !FIELDS.contains(&key.as_str())) {
        return Err(DeltafinError::new(format!(
            "target-model contract mismatch: dsa_config has unaudited field {unknown:?}"
        )));
    }
    // DSA replaces attention on exactly the full-attention layers.
    if field(dsa, "dsa_layers")? != field(linear, "full_attn_layers")? {
        return Err(DeltafinError::new(
            "target-model contract mismatch: dsa_config.dsa_layers differ from full_attn_layers",
        ));
    }
    // NoPE indexer keys, LayerNorm key norm, and an indexer on every DSA
    // layer (no index sharing).
    require_usize(dsa, "index_rope_dim", 0)?;
    require_string(dsa, "index_k_norm_type", "layernorm")?;
    require_usize(dsa, "index_topk_freq", 1)?;
    require_usize(dsa, "index_skip_topk_offset", 1)?;
    Ok(DsaSpec {
        index_topk: required_usize(dsa, "index_topk")?,
        index_head_dim: required_usize(dsa, "index_head_dim")?,
        index_num_heads: required_usize(dsa, "index_num_heads")?,
    })
}

fn layer_kinds(linear: &Map<String, Value>, layers: usize) -> Result<Vec<LayerKind>> {
    let mut kinds = vec![None; layers];
    assign_layers(linear, "kda_layers", LayerKind::Kda, &mut kinds)?;
    assign_layers(linear, "full_attn_layers", LayerKind::Mla, &mut kinds)?;
    kinds
        .into_iter()
        .enumerate()
        .map(|(index, kind)| {
            kind.ok_or_else(|| {
                DeltafinError::new(format!(
                    "layer schedule omits one-based layer {}",
                    index + 1
                ))
            })
        })
        .collect()
}

fn assign_layers(
    object: &Map<String, Value>,
    name: &str,
    kind: LayerKind,
    output: &mut [Option<LayerKind>],
) -> Result<()> {
    let values = field(object, name)?
        .as_array()
        .ok_or_else(|| DeltafinError::new(format!("{name} must be an array")))?;
    for value in values {
        let one_based = value
            .as_u64()
            .and_then(|number| usize::try_from(number).ok())
            .filter(|number| *number > 0 && *number <= output.len())
            .ok_or_else(|| {
                DeltafinError::new(format!(
                    "{name} contains an invalid one-based layer index: {value}"
                ))
            })?;
        let slot = &mut output[one_based - 1];
        if slot.replace(kind).is_some() {
            return Err(DeltafinError::new(format!(
                "layer schedule repeats one-based layer {one_based}"
            )));
        }
    }
    Ok(())
}

fn field<'a>(object: &'a Map<String, Value>, name: &str) -> Result<&'a Value> {
    object
        .get(name)
        .ok_or_else(|| DeltafinError::new(format!("model config is missing {name}")))
}

fn object<'a>(value: &'a Value, name: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| DeltafinError::new(format!("{name} must be a JSON object")))
}

fn required_usize(object: &Map<String, Value>, name: &str) -> Result<usize> {
    field(object, name)?
        .as_u64()
        .and_then(|number| usize::try_from(number).ok())
        .ok_or_else(|| DeltafinError::new(format!("{name} must be a non-negative integer")))
}

fn require_string(object: &Map<String, Value>, name: &str, expected: &str) -> Result<()> {
    let actual = field(object, name)?.as_str();
    if actual == Some(expected) {
        Ok(())
    } else {
        Err(DeltafinError::new(format!(
            "target-model contract mismatch: {name}={actual:?}, expected {expected:?}"
        )))
    }
}

fn require_bool(object: &Map<String, Value>, name: &str, expected: bool) -> Result<()> {
    let actual = field(object, name)?.as_bool();
    if actual == Some(expected) {
        Ok(())
    } else {
        Err(DeltafinError::new(format!(
            "target-model contract mismatch: {name}={actual:?}, expected {expected}"
        )))
    }
}

fn require_number(object: &Map<String, Value>, name: &str, expected: f64) -> Result<()> {
    let actual = field(object, name)?.as_f64();
    if actual == Some(expected) {
        Ok(())
    } else {
        Err(DeltafinError::new(format!(
            "target-model contract mismatch: {name}={actual:?}, expected {expected}"
        )))
    }
}

fn require_usize(object: &Map<String, Value>, name: &str, expected: usize) -> Result<()> {
    let actual = required_usize(object, name)?;
    if actual == expected {
        Ok(())
    } else {
        Err(DeltafinError::new(format!(
            "target-model contract mismatch: {name}={actual}, expected {expected}"
        )))
    }
}

fn io_error(operation: &str, path: &Path, error: std::io::Error) -> DeltafinError {
    DeltafinError::new(format!(
        "{operation} model config {}: {error}",
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(1);

    fn repository_config() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../k3-meta/config.json")
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn validates_the_installed_full_k3_contract_without_python() {
        let spec = ModelSpec::load(&repository_config()).unwrap();
        assert_eq!(spec.kda_layers(), 69);
        assert_eq!(spec.mla_layers(), 24);
        assert_eq!(spec.layers[0], LayerKind::Kda);
        assert_eq!(spec.layers[3], LayerKind::Mla);
        assert_eq!(spec.layers[92], LayerKind::Mla);
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn rejects_a_quality_reducing_top_k_before_weights_open() {
        let original = fs::read_to_string(repository_config()).unwrap();
        let changed = original.replace(
            "\"num_experts_per_token\": 16",
            "\"num_experts_per_token\": 8",
        );
        assert_ne!(changed, original);
        let path = temporary_path();
        fs::write(&path, changed).unwrap();
        let error = ModelSpec::load(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(error.to_string().contains("num_experts_per_token=8"));
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn rejects_duplicate_or_missing_layer_assignments() {
        let original = fs::read_to_string(repository_config()).unwrap();
        // A DSA (K3.1) config mirrors full_attn_layers in dsa_layers; change
        // both so the layer-schedule check, not the mirror check, answers.
        let changed = original
            .replace(
                "\"full_attn_layers\": [\n        4,",
                "\"full_attn_layers\": [\n        1,",
            )
            .replace("\"dsa_layers\": [\n        4,", "\"dsa_layers\": [\n        1,");
        assert_ne!(changed, original);
        let path = temporary_path();
        fs::write(&path, changed).unwrap();
        let error = ModelSpec::load(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(error.to_string().contains("repeats one-based layer 1"));
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn rejects_a_different_layer_permutation_with_the_same_counts() {
        let original = fs::read_to_string(repository_config()).unwrap();
        let mut document: Value = serde_json::from_str(&original).unwrap();
        let linear = document["text_config"]["linear_attn_config"]
            .as_object_mut()
            .unwrap();
        let kda = linear["kda_layers"].as_array_mut().unwrap();
        *kda.iter_mut()
            .find(|value| value.as_u64() == Some(3))
            .unwrap() = Value::from(4);
        let mla = linear["full_attn_layers"].as_array_mut().unwrap();
        *mla.iter_mut()
            .find(|value| value.as_u64() == Some(4))
            .unwrap() = Value::from(3);
        let permuted = Value::Array(mla.clone());
        if let Some(dsa) = document["text_config"].get_mut("dsa_config") {
            dsa["dsa_layers"] = permuted;
        }
        let path = temporary_path();
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let error = ModelSpec::load(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(
            error
                .to_string()
                .contains("one-based layer 3 is Mla, expected Kda")
        );
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn rejects_text_token_ids_that_disagree_with_the_root_contract() {
        let original = fs::read_to_string(repository_config()).unwrap();
        let mut document: Value = serde_json::from_str(&original).unwrap();
        document["text_config"]["eos_token_id"] = Value::from(1);
        let path = temporary_path();
        fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let error = ModelSpec::load(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        let message = error.to_string();
        assert!(message.contains("eos_token_id=1"));
        assert!(message.contains("expected 163586"));
    }

    fn load_mutated(document: &Value) -> Result<ModelSpec> {
        let path = temporary_path();
        fs::write(&path, serde_json::to_vec(document).unwrap()).unwrap();
        let result = ModelSpec::load(&path);
        fs::remove_file(path).unwrap();
        result
    }

    #[test]
    #[ignore = "requires an installed k3-meta fixture (deltafin setup); run with --include-ignored on a machine with K3 metadata present"]
    fn dsa_targets_are_pinned_and_bounded_to_their_dense_window() {
        let original = fs::read_to_string(repository_config()).unwrap();
        let installed: Value = serde_json::from_str(&original).unwrap();
        let spec = ModelSpec::load(&repository_config()).unwrap();
        // Build a K3.1 document from whichever target is installed.
        let mut k31 = installed.clone();
        let mut k3 = installed;
        let layers = k31["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        k31["model_type"] = Value::from("kimi_k31");
        k31["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": layers,
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_num_heads": 32,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1
        });
        k3["model_type"] = Value::from("kimi_k3");
        k3["text_config"].as_object_mut().unwrap().remove("dsa_config");

        let dense = load_mutated(&k3).unwrap();
        assert_eq!(dense.target, TargetModel::K3);
        assert_eq!(dense.dsa, None);
        assert_eq!(dense.exact_context_tokens(), 1_048_576);

        let sparse = load_mutated(&k31).unwrap();
        assert_eq!(sparse.target, TargetModel::K31Pro);
        assert_eq!(sparse.dsa, Some(K31_DSA));
        assert_eq!(sparse.exact_context_tokens(), 2048);
        assert_eq!(spec.target, if spec.dsa.is_some() { TargetModel::K31Pro } else { TargetModel::K3 });

        let rejects = |mutate: &dyn Fn(&mut Value), needle: &str| {
            let mut document = k31.clone();
            mutate(&mut document);
            let error = load_mutated(&document).unwrap_err().to_string();
            assert!(error.contains(needle), "{needle:?} not in {error:?}");
        };
        rejects(&|d| d["text_config"]["dsa_config"]["index_topk"] = Value::from(1024), "dsa=");
        rejects(&|d| d["text_config"]["dsa_config"]["index_num_heads"] = Value::from(64), "dsa=");
        rejects(&|d| d["text_config"]["dsa_config"]["index_rope_dim"] = Value::from(64), "index_rope_dim");
        rejects(&|d| d["text_config"]["dsa_config"]["index_topk_freq"] = Value::from(2), "index_topk_freq");
        rejects(
            &|d| d["text_config"]["dsa_config"]["index_k_norm_type"] = Value::from("rmsnorm"),
            "index_k_norm_type",
        );
        rejects(&|d| d["text_config"]["dsa_config"]["indexer_use_fp8"] = Value::from(true), "unaudited field");
        rejects(&|d| d["text_config"]["dsa_config"]["dsa_layers"] = Value::from(vec![4, 8]), "dsa_layers differ");
        rejects(
            &|d| {
                d["text_config"].as_object_mut().unwrap().remove("dsa_config");
            },
            "missing dsa_config",
        );
        rejects(&|d| d["model_type"] = Value::from("kimi_k32"), "model_type");
        // A K3 config must not smuggle in a sparse-attention block.
        let mut smuggled = k3.clone();
        smuggled["text_config"]["dsa_config"] = k31["text_config"]["dsa_config"].clone();
        assert!(
            load_mutated(&smuggled)
                .unwrap_err()
                .to_string()
                .contains("must not carry dsa_config")
        );
    }

    fn temporary_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "deltafin-model-spec-{}-{}-{}.json",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed),
            // Test thread names contain `::`, which Windows forbids in a
            // file name.
            std::thread::current()
                .name()
                .unwrap_or("test")
                .replace(':', "_")
        ))
    }
}
