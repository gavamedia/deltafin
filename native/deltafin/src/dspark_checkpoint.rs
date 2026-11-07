//! Strict admission for the pinned DSpark proposal checkpoints.
//!
//! Two drafts are pinned: Inferact's K3 DSpark and its Kimi K3.1 Pro preview.
//! This parser intentionally performs no dynamic model import and depends on
//! no Python/safetensors runtime. It opens the installed files with
//! `O_NOFOLLOW`, pins their live inode/length, rejects duplicate JSON keys,
//! and validates the complete BF16 tensor allowlist before any provider is
//! permitted to materialize proposal weights.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::{self, Formatter};
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value, json};

use crate::error::{DeltafinError, Result};
use crate::k3_source::TargetModel;
use crate::packfile::{Digest, digest_bytes, digest_open_file};
use crate::sys::fs::{self as sys_fs, Open};

pub const CHECKPOINT_BASENAME: &str = "model.safetensors";
pub const CONFIG_BASENAME: &str = "config.json";
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 64 * 1024;
const EMBEDDING_TENSOR: &str = "embed_tokens.weight";

/// One pinned file of a DSpark repository revision.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct DSparkFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Everything that identifies one pinned DSpark draft: its repository
/// revision, every file, the Safetensors roster and the model geometry.
/// Artifacts exist only as the statics below, so equality is identity.
#[derive(Debug)]
pub struct DSparkArtifact {
    pub label: &'static str,
    pub model_id: &'static str,
    pub revision: &'static str,
    /// The target checkpoint this draft was trained against (identity only).
    pub trained_target_revision: &'static str,
    /// Install directory below the model root.
    pub directory: &'static str,
    pub checkpoint_bytes: u64,
    pub header_bytes: u64,
    pub parameter_count: u64,
    pub tensor_count: usize,
    /// Whether the public file carries a copy of the target embedding, which
    /// Deltafin borrows from the target instead of materializing.
    pub has_embedding: bool,
    /// Query rows attend causally inside the draft block. vLLM resolves this
    /// from `dflash_config.causal`; a draft without it is non-causal.
    pub causal_query_block: bool,
    pub config: DSparkConfig,
    /// `.gitattributes`, `LICENSE`, `README.md`, `config.json`, checkpoint.
    pub(crate) files: [DSparkFile; 5],
    header_metadata: fn() -> Value,
    expected_config: fn() -> Value,
}

pub static K3_DSPARK: DSparkArtifact = DSparkArtifact {
    label: "Kimi-K3-DSpark",
    model_id: "Inferact/Kimi-K3-DSpark",
    revision: "cf6b8244620e7ea4b0651d214f28e89eac75bed6",
    trained_target_revision: "cdd2e49a",
    directory: "k3-draft-dspark",
    checkpoint_bytes: 7_124_633_450,
    header_bytes: 7_520,
    parameter_count: 3_562_312_961,
    tensor_count: 68,
    has_embedding: true,
    causal_query_block: false,
    config: DSparkConfig::K3,
    files: [
        DSparkFile {
            name: ".gitattributes",
            size: 1_519,
            sha256: "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
        },
        DSparkFile {
            name: "LICENSE",
            size: 3_065,
            sha256: "20c797ce19af0c17de52c6afb144644768a591c521655f5ebf5712c9850f2887",
        },
        DSparkFile {
            name: "README.md",
            size: 6_316,
            sha256: "4734eec1b55b5b40b4050512a029808aea117f24440dcaf27815efd1127a88dc",
        },
        DSparkFile {
            name: CONFIG_BASENAME,
            size: 1_251,
            sha256: "5a3c2f4f91c965ed93b14de5f12a4e9c17fd98d8c99916ed2deb26ce8702f970",
        },
        DSparkFile {
            name: CHECKPOINT_BASENAME,
            size: 7_124_633_450,
            sha256: "f9972a636d92a11994cdcfc88fd4c5b5d50d6eb2a89af016031593b8c65c2053",
        },
    ],
    header_metadata: k3_header_metadata,
    expected_config: k3_config_document,
};

pub static K31_DSPARK: DSparkArtifact = DSparkArtifact {
    label: "Kimi-K3.1-Pro-DSpark-preview",
    model_id: "Inferact/Kimi-K3.1-Pro-DSpark-preview",
    revision: "6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94",
    trained_target_revision: "d9e99b07",
    directory: "k31-draft-dspark",
    checkpoint_bytes: 5_373_511_978,
    header_bytes: 7_456,
    parameter_count: 2_686_752_257,
    tensor_count: 67,
    has_embedding: false,
    causal_query_block: true,
    config: DSparkConfig::K31,
    files: [
        DSparkFile {
            name: ".gitattributes",
            size: 1_519,
            sha256: "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
        },
        DSparkFile {
            name: "LICENSE",
            size: 3_077,
            sha256: "da05c356f773d22a0e1c6de390f280304d7cee6eb56fa161aa789d30dedba63b",
        },
        DSparkFile {
            name: "README.md",
            size: 2_358,
            sha256: "609f763e9f07db29216ff690fa7b0213dd62d155e45cc06383f3ef8979e36510",
        },
        DSparkFile {
            name: CONFIG_BASENAME,
            size: 1_756,
            sha256: "5b4b99b3f8c1b447e2c335b1aa448096ebe0a980fe987bc97c0fdb47f0d50824",
        },
        DSparkFile {
            name: CHECKPOINT_BASENAME,
            size: 5_373_511_978,
            sha256: "610afd80871fbba917c7f3ae08a097721f42787ac931c24269b8497fcfc6b5c0",
        },
    ],
    header_metadata: k31_header_metadata,
    expected_config: k31_config_document,
};

pub static DSPARK_ARTIFACTS: [&DSparkArtifact; 2] = [&K3_DSPARK, &K31_DSPARK];

impl PartialEq for DSparkArtifact {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for DSparkArtifact {}

impl DSparkArtifact {
    /// The draft pinned for a target checkpoint.
    pub fn for_target(target: TargetModel) -> &'static Self {
        match target {
            TargetModel::K3 => &K3_DSPARK,
            TargetModel::K31Pro => &K31_DSPARK,
        }
    }

    pub(crate) fn config_file(&self) -> &DSparkFile {
        &self.files[3]
    }

    pub(crate) fn checkpoint_file(&self) -> &DSparkFile {
        &self.files[4]
    }

    pub fn weights_sha256(&self) -> &'static str {
        self.files[4].sha256
    }

    /// Tensors Deltafin materializes for the draft (never the embedding).
    pub fn owned_tensor_count(&self) -> usize {
        self.tensor_count - usize::from(self.has_embedding)
    }

    /// Parameters Deltafin materializes for the draft.
    pub fn owned_parameter_count(&self) -> u64 {
        if self.has_embedding {
            self.parameter_count - self.config.vocab_size * self.config.hidden_size
        } else {
            self.parameter_count
        }
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct DSparkConfig {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub layers: u64,
    pub attention_heads: u64,
    pub q_lora_rank: u64,
    pub kv_lora_rank: u64,
    pub qk_nope_head_dim: u64,
    pub qk_rope_head_dim: u64,
    pub value_head_dim: u64,
    pub vocab_size: u64,
    pub target_layers: [u32; 5],
    pub mask_token_id: u32,
    pub eos_token_id: u32,
    pub markov_rank: u64,
    pub maximum_drafts: usize,
    pub maximum_context: u64,
}

impl DSparkConfig {
    pub const K3: Self = Self {
        hidden_size: 7_168,
        intermediate_size: 14_336,
        layers: 5,
        attention_heads: 64,
        q_lora_rank: 1_536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        value_head_dim: 128,
        vocab_size: 163_840,
        target_layers: [2, 23, 47, 71, 89],
        mask_token_id: 163_837,
        eos_token_id: 163_586,
        markov_rank: 256,
        maximum_drafts: 7,
        maximum_context: 1_048_576,
    };

    pub const K31: Self = Self {
        attention_heads: 96,
        target_layers: [75, 79, 83, 87, 91],
        mask_token_id: 163_839,
        markov_rank: 512,
        ..Self::K3
    };

    pub const fn target_context_width(self) -> u64 {
        self.hidden_size * self.target_layers.len() as u64
    }

    pub const fn latent_cache_width(self) -> u64 {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn load(directory: &Path, artifact: &DSparkArtifact) -> Result<Self> {
        let path = directory.join(CONFIG_BASENAME);
        let expected_bytes = artifact.config_file().size;
        let (mut file, identity) = open_regular(&path, Some(expected_bytes))?;
        let mut raw = Vec::with_capacity(expected_bytes as usize);
        file.by_ref()
            .take(MAX_CONFIG_BYTES.saturating_add(1))
            .read_to_end(&mut raw)
            .map_err(|error| io_error("read DSpark config", &path, error))?;
        if raw.len() as u64 != expected_bytes {
            return Err(DeltafinError::new(format!(
                "{} changed length while reading",
                path.display()
            )));
        }
        identity.validate(&file, &path)?;
        validate_config_bytes(&raw, artifact)?;
        Ok(artifact.config)
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct DSparkTensor {
    pub name: String,
    pub shape: Box<[u64]>,
    /// Absolute byte range inside the admitted checkpoint descriptor.
    pub bytes: Range<u64>,
    /// The target embedding is present in the public artifact but must be
    /// borrowed from K3 rather than materialized as a duplicate DSpark weight.
    pub owned_by_dspark: bool,
}

#[derive(Debug)]
pub struct DSparkCheckpoint {
    artifact: &'static DSparkArtifact,
    path: PathBuf,
    file: File,
    identity: FileIdentity,
    tensors: Box<[DSparkTensor]>,
    data_start: u64,
}

impl DSparkCheckpoint {
    pub fn open(directory: &Path, artifact: &'static DSparkArtifact) -> Result<Self> {
        let path = directory.join(CHECKPOINT_BASENAME);
        if path.file_name() != Some(OsStr::new(CHECKPOINT_BASENAME)) {
            return Err(DeltafinError::new(
                "DSpark checkpoint basename is not allowlisted",
            ));
        }
        let (mut file, identity) = open_regular(&path, Some(artifact.checkpoint_bytes))?;
        let mut prefix = [0_u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|error| io_error("read DSpark safetensors prefix", &path, error))?;
        let header_length = u64::from_le_bytes(prefix);
        if !(2..=MAX_SAFETENSORS_HEADER_BYTES).contains(&header_length)
            || header_length != artifact.header_bytes
        {
            return Err(DeltafinError::new(format!(
                "DSpark safetensors header is {header_length} bytes; expected pinned {}",
                artifact.header_bytes
            )));
        }
        let mut raw_header = vec![
            0_u8;
            usize::try_from(header_length).map_err(|_| {
                DeltafinError::new("DSpark safetensors header does not fit usize")
            })?
        ];
        file.read_exact(&mut raw_header)
            .map_err(|error| io_error("read DSpark safetensors header", &path, error))?;
        identity.validate(&file, &path)?;

        let (mut tensors, data_start) = validate_header(&raw_header, artifact)?;
        identity.validate(&file, &path)?;
        tensors.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(Self {
            artifact,
            path,
            file,
            identity,
            tensors: tensors.into_boxed_slice(),
            data_start,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn artifact(&self) -> &'static DSparkArtifact {
        self.artifact
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn tensors(&self) -> &[DSparkTensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&DSparkTensor> {
        self.tensors
            .binary_search_by(|tensor| tensor.name.as_str().cmp(name))
            .ok()
            .map(|index| &self.tensors[index])
    }

    pub fn owned_storage_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|tensor| tensor.owned_by_dspark)
            .map(|tensor| tensor.bytes.end - tensor.bytes.start)
            .sum()
    }

    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    pub(crate) fn validate_live_identity(&self) -> Result<()> {
        self.identity.validate(&self.file, &self.path)
    }

    /// Full digest verification is deliberately explicit so the future
    /// provider loader can fuse it with its one streaming materialization
    /// pass instead of rereading the multi-gigabyte file at every startup.
    pub fn verify_full_digest(&self) -> Result<()> {
        let digest = digest_open_file(&self.file, &self.path)
            .map_err(|error| DeltafinError::new(error.to_string()))?;
        self.identity.validate(&self.file, &self.path)?;
        if digest != digest_from_hex(self.artifact.weights_sha256())? {
            return Err(DeltafinError::new(
                "DSpark checkpoint SHA-256 does not match the pinned artifact",
            ));
        }
        Ok(())
    }
}

pub(crate) fn validate_config_bytes(raw: &[u8], artifact: &DSparkArtifact) -> Result<()> {
    let pinned = artifact.config_file();
    if raw.len() as u64 != pinned.size {
        return Err(DeltafinError::new(format!(
            "DSpark config is {} bytes; expected {}",
            raw.len(),
            pinned.size
        )));
    }
    if digest_bytes(raw) != digest_from_hex(pinned.sha256)? {
        return Err(DeltafinError::new(format!(
            "DSpark config SHA-256 does not match the pinned {}",
            artifact.label
        )));
    }
    let actual = strict_json(raw, "DSpark config")?;
    exact_json_object(&actual, &(artifact.expected_config)(), "DSpark config")
}

pub(crate) fn validate_safetensors_prefix(prefix: &[u8], artifact: &DSparkArtifact) -> Result<()> {
    let expected = usize::try_from(8 + artifact.header_bytes)
        .map_err(|_| DeltafinError::new("DSpark prefix length does not fit usize"))?;
    if prefix.len() != expected {
        return Err(DeltafinError::new(format!(
            "DSpark safetensors prefix is {} bytes; expected {expected}",
            prefix.len()
        )));
    }
    let header_length = u64::from_le_bytes(prefix[..8].try_into().expect("eight-byte prefix"));
    if header_length != artifact.header_bytes {
        return Err(DeltafinError::new(format!(
            "DSpark safetensors header is {header_length} bytes; expected pinned {}",
            artifact.header_bytes
        )));
    }
    validate_header(&prefix[8..], artifact).map(|_| ())
}

fn validate_header(
    raw_header: &[u8],
    artifact: &DSparkArtifact,
) -> Result<(Vec<DSparkTensor>, u64)> {
    if raw_header.len() as u64 != artifact.header_bytes {
        return Err(DeltafinError::new(
            "DSpark safetensors header has the wrong length",
        ));
    }
    let root = strict_json(raw_header, "DSpark safetensors header")?;
    let root = root.as_object().ok_or_else(|| {
        DeltafinError::new("DSpark safetensors header root must be a JSON object")
    })?;
    if root.get("__metadata__") != Some(&(artifact.header_metadata)()) {
        return Err(DeltafinError::new(
            "DSpark safetensors metadata does not match the pin",
        ));
    }
    let expected = checkpoint_schema(artifact);
    let actual_count = root.len() - usize::from(root.contains_key("__metadata__"));
    if actual_count != artifact.tensor_count {
        return Err(DeltafinError::new(format!(
            "DSpark checkpoint has {actual_count} tensors; expected {}",
            artifact.tensor_count
        )));
    }
    let unexpected: Vec<_> = root
        .keys()
        .filter(|name| name.as_str() != "__metadata__" && !expected.contains_key(*name))
        .cloned()
        .collect();
    let missing: Vec<_> = expected
        .keys()
        .filter(|name| !root.contains_key(*name))
        .cloned()
        .collect();
    if !missing.is_empty() || !unexpected.is_empty() {
        return Err(DeltafinError::new(format!(
            "DSpark checkpoint tensor allowlist differs; missing={missing:?}, unexpected={unexpected:?}"
        )));
    }
    let data_start = 8 + artifact.header_bytes;
    let data_bytes = artifact.checkpoint_bytes - data_start;
    let mut tensors = Vec::with_capacity(expected.len());
    for (name, expected_shape) in expected {
        let descriptor = root
            .get(&name)
            .and_then(Value::as_object)
            .ok_or_else(|| DeltafinError::new(format!("{name}: descriptor is not an object")))?;
        let fields: std::collections::BTreeSet<_> = descriptor.keys().map(String::as_str).collect();
        let required = std::collections::BTreeSet::from(["data_offsets", "dtype", "shape"]);
        if fields != required {
            return Err(DeltafinError::new(format!(
                "{name}: descriptor fields must be exactly dtype, shape, data_offsets"
            )));
        }
        if descriptor.get("dtype").and_then(Value::as_str) != Some("BF16") {
            return Err(DeltafinError::new(format!(
                "{name}: only the pinned BF16 proposal tensor is allowed"
            )));
        }
        let shape = u64_array(descriptor.get("shape"), &format!("{name}.shape"))?;
        if shape.as_slice() != expected_shape.as_slice() {
            return Err(DeltafinError::new(format!(
                "{name}: shape {shape:?} differs from {expected_shape:?}"
            )));
        }
        let offsets = u64_array(
            descriptor.get("data_offsets"),
            &format!("{name}.data_offsets"),
        )?;
        if offsets.len() != 2 || offsets[1] < offsets[0] {
            return Err(DeltafinError::new(format!(
                "{name}: data_offsets must be an increasing pair"
            )));
        }
        let elements = expected_shape
            .iter()
            .try_fold(1_u64, |product, &dimension| {
                product.checked_mul(dimension).ok_or_else(|| {
                    DeltafinError::new(format!("{name}: shape product overflows u64"))
                })
            })?;
        let expected_bytes = elements
            .checked_mul(2)
            .ok_or_else(|| DeltafinError::new(format!("{name}: BF16 length overflows u64")))?;
        if offsets[1] - offsets[0] != expected_bytes || offsets[1] > data_bytes {
            return Err(DeltafinError::new(format!(
                "{name}: data range does not match its exact BF16 shape"
            )));
        }
        tensors.push(DSparkTensor {
            owned_by_dspark: name != EMBEDDING_TENSOR,
            name,
            shape: shape.into_boxed_slice(),
            bytes: data_start + offsets[0]..data_start + offsets[1],
        });
    }
    let mut by_offset: Vec<_> = tensors.iter().collect();
    by_offset.sort_by_key(|tensor| tensor.bytes.start);
    let mut cursor = data_start;
    for tensor in by_offset {
        if tensor.bytes.start != cursor {
            return Err(DeltafinError::new(format!(
                "{}: checkpoint data ranges overlap or leave a gap before byte {}",
                tensor.name, tensor.bytes.start
            )));
        }
        cursor = tensor.bytes.end;
    }
    if cursor != artifact.checkpoint_bytes {
        return Err(DeltafinError::new(format!(
            "DSpark checkpoint has trailing or missing payload bytes: covered {cursor}, expected {}",
            artifact.checkpoint_bytes
        )));
    }
    Ok((tensors, data_start))
}

/// Identity of an admitted proposal-model file, checked again around every
/// read so a swapped or rewritten file is refused. Shared with EAGLE-3.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct FileIdentity {
    device: u64,
    inode: u64,
    length: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
}

impl FileIdentity {
    fn from(metadata: &sys_fs::Stat) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.len(),
            modified_seconds: metadata.mtime(),
            modified_nanoseconds: metadata.mtime_nsec(),
        }
    }

    pub(crate) fn validate(self, file: &File, path: &Path) -> Result<()> {
        let metadata = sys_fs::fstat(&file)
            .map_err(|error| io_error("stat admitted proposal-model file", path, error))?;
        if !metadata.is_file() || Self::from(&metadata) != self {
            return Err(DeltafinError::new(format!(
                "admitted proposal-model file changed while open: {}",
                path.display()
            )));
        }
        Ok(())
    }
}

pub(crate) fn open_regular(
    path: &Path,
    expected_length: Option<u64>,
) -> Result<(File, FileIdentity)> {
    let before = sys_fs::lstat(path)
        .map_err(|error| io_error("inspect proposal-model file", path, error))?;
    if before.file_type().is_symlink() || !before.is_file() {
        return Err(DeltafinError::new(format!(
            "proposal-model input must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    if expected_length.is_some_and(|length| before.len() != length) {
        return Err(DeltafinError::new(format!(
            "{} is {} bytes; expected exact pinned length {}",
            path.display(),
            before.len(),
            expected_length.unwrap_or_default(),
        )));
    }
    let file = Open::new()
        .read(true)
        .no_follow()
        .open(path)
        .map_err(|error| {
            io_error("open proposal-model file without following symlinks", path, error)
        })?;
    let opened = sys_fs::fstat(&file)
        .map_err(|error| io_error("stat opened proposal-model file", path, error))?;
    if !opened.is_file()
        || (before.dev(), before.ino()) != (opened.dev(), opened.ino())
        || expected_length.is_some_and(|length| opened.len() != length)
    {
        return Err(DeltafinError::new(format!(
            "proposal-model file changed identity while opening: {}",
            path.display()
        )));
    }
    Ok((file, FileIdentity::from(&opened)))
}

fn checkpoint_schema(artifact: &DSparkArtifact) -> BTreeMap<String, Vec<u64>> {
    let config = artifact.config;
    let mut schema = BTreeMap::new();
    schema.insert("confidence_head.proj.bias".into(), vec![1]);
    schema.insert(
        "confidence_head.proj.weight".into(),
        vec![1, config.hidden_size + config.markov_rank],
    );
    schema.insert("context_norm.weight".into(), vec![config.hidden_size]);
    schema.insert(
        "context_proj.weight".into(),
        vec![config.hidden_size, config.target_context_width()],
    );
    if artifact.has_embedding {
        schema.insert(
            EMBEDDING_TENSOR.into(),
            vec![config.vocab_size, config.hidden_size],
        );
    }
    schema.insert("final_norm.weight".into(), vec![config.hidden_size]);
    for layer in 0..config.layers {
        let prefix = format!("layers.{layer}");
        schema.insert(
            format!("{prefix}.input_layernorm.weight"),
            vec![config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.mlp.down_proj.weight"),
            vec![config.hidden_size, config.intermediate_size],
        );
        schema.insert(
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![config.intermediate_size, config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.mlp.up_proj.weight"),
            vec![config.intermediate_size, config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.post_attention_layernorm.weight"),
            vec![config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.self_attn.kv_a_layernorm.weight"),
            vec![config.kv_lora_rank],
        );
        schema.insert(
            format!("{prefix}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![config.latent_cache_width(), config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.self_attn.kv_b_proj.weight"),
            vec![
                config.attention_heads * (config.qk_nope_head_dim + config.value_head_dim),
                config.kv_lora_rank,
            ],
        );
        schema.insert(
            format!("{prefix}.self_attn.o_proj.weight"),
            vec![
                config.hidden_size,
                config.attention_heads * config.value_head_dim,
            ],
        );
        schema.insert(
            format!("{prefix}.self_attn.q_a_layernorm.weight"),
            vec![config.q_lora_rank],
        );
        schema.insert(
            format!("{prefix}.self_attn.q_a_proj.weight"),
            vec![config.q_lora_rank, config.hidden_size],
        );
        schema.insert(
            format!("{prefix}.self_attn.q_b_proj.weight"),
            vec![
                config.attention_heads * (config.qk_nope_head_dim + config.qk_rope_head_dim),
                config.q_lora_rank,
            ],
        );
    }
    schema.insert(
        "markov_head.markov_w1.weight".into(),
        vec![config.vocab_size, config.markov_rank],
    );
    schema.insert(
        "markov_head.markov_w2.weight".into(),
        vec![config.vocab_size, config.markov_rank],
    );
    schema
}

fn k3_header_metadata() -> Value {
    json!({"torchspec_version": "0.1.0"})
}

fn k31_header_metadata() -> Value {
    json!({"format": "pt", "source_format": "speculators", "export_format": "k3_dspark"})
}

/// The exact public K3.1 draft config. `dflash_config.causal` is what makes
/// vLLM run its query block causally; `attn_factor` is not read by vLLM.
fn k31_config_document() -> Value {
    json!({
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 7168,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "kv_lora_rank": 512,
        "layer_types": [
            "full_attention",
            "full_attention",
            "full_attention",
            "full_attention",
            "full_attention"
        ],
        "num_attention_heads": 96,
        "num_hidden_layers": 5,
        "num_key_value_heads": 96,
        "pad_token_id": 163839,
        "q_lora_rank": 1536,
        "qk_head_dim": 192,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-05,
        "rope_interleave": true,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
            "attn_factor": 0.7426255848312643
        },
        "sliding_window": null,
        "tie_word_embeddings": false,
        "use_cache": true,
        "use_sliding_window": false,
        "v_head_dim": 128,
        "vocab_size": 163840,
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "max_position_embeddings": 1048576,
        "rope_theta": 1000000.0,
        "num_target_layers": 5,
        "target_hidden_size": 7168,
        "target_num_hidden_layers": 93,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "mask_token_id": 163839,
        "markov_rank": 512,
        "markov_head_type": "vanilla",
        "enable_confidence_head": true,
        "confidence_head_with_markov": true,
        "sample_from_anchor": true,
        "block_size": 7,
        "sliding_window_non_causal": false,
        "full_attention_causal": true,
        "dflash_config": {"causal": true},
        "draft_vocab_size": 163840,
        "torch_dtype": "bfloat16"
    })
}

fn k3_config_document() -> Value {
    json!({
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": 7168,
        "intermediate_size": 14336,
        "num_hidden_layers": 5,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": false,
        "mla_use_output_gate": false,
        "vocab_size": 163840,
        "rms_norm_eps": 1e-05,
        "max_position_embeddings": 1048576,
        "rope_theta": 50000.0,
        "num_target_layers": 5,
        "target_hidden_size": 7168,
        "target_num_hidden_layers": 93,
        "target_layer_ids": [2, 23, 47, 71, 89],
        "mask_token_id": 163837,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": true,
        "confidence_head_with_markov": true,
        "tie_word_embeddings": false,
        "draft_vocab_size": 163840,
        "_torchspec_version": "0.1.0",
        "torch_dtype": "bfloat16",
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": 50000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        }
    })
}

fn exact_json_object(actual: &Value, expected: &Value, label: &str) -> Result<()> {
    let actual = actual
        .as_object()
        .ok_or_else(|| DeltafinError::new(format!("{label} root must be a JSON object")))?;
    let expected = expected
        .as_object()
        .expect("owned expected config is an object");
    let missing: Vec<_> = expected
        .keys()
        .filter(|key| !actual.contains_key(*key))
        .cloned()
        .collect();
    let extra: Vec<_> = actual
        .keys()
        .filter(|key| !expected.contains_key(*key))
        .cloned()
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(DeltafinError::new(format!(
            "{label} fields differ; missing={missing:?}, extra={extra:?}"
        )));
    }
    for (key, expected_value) in expected {
        if actual.get(key) != Some(expected_value) {
            return Err(DeltafinError::new(format!(
                "{label}.{key} differs from the pinned model contract"
            )));
        }
    }
    Ok(())
}

fn u64_array(value: Option<&Value>, label: &str) -> Result<Vec<u64>> {
    let values = value
        .and_then(Value::as_array)
        .ok_or_else(|| DeltafinError::new(format!("{label} must be an array")))?;
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| DeltafinError::new(format!("{label} contains a non-u64 value")))
        })
        .collect()
}

pub(crate) fn digest_from_hex(text: &str) -> Result<Digest> {
    if text.len() != 64 {
        return Err(DeltafinError::new(
            "SHA-256 text must contain 64 hex digits",
        ));
    }
    let mut digest = [0_u8; 32];
    for (index, output) in digest.iter_mut().enumerate() {
        let offset = index * 2;
        *output = u8::from_str_radix(&text[offset..offset + 2], 16)
            .map_err(|_| DeltafinError::new("SHA-256 text contains a non-hex digit"))?;
    }
    Ok(digest)
}

#[derive(Debug)]
struct StrictJson(Value);

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictJsonVisitor)
    }
}

struct StrictJsonVisitor;

impl<'de> Visitor<'de> for StrictJsonVisitor {
    type Value = StrictJson;

    fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("a duplicate-free JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictJson(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictJson(Value::Number(Number::from(value))))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictJson(Value::Number(Number::from(value))))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Number::from_f64(value)
            .map(Value::Number)
            .map(StrictJson)
            .ok_or_else(|| E::custom("JSON number is not finite"))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.visit_string(value.to_owned())
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictJson(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictJson(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element::<StrictJson>()? {
            values.push(value.0);
        }
        Ok(StrictJson(Value::Array(values)))
    }

    fn visit_map<A>(self, mut object: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut values = Map::new();
        while let Some(key) = object.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(de::Error::custom(format!(
                    "duplicate JSON key is forbidden: {key}"
                )));
            }
            let value = object.next_value::<StrictJson>()?;
            values.insert(key, value.0);
        }
        Ok(StrictJson(Value::Object(values)))
    }
}

pub(crate) fn strict_json(raw: &[u8], label: &str) -> Result<Value> {
    let mut deserializer = serde_json::Deserializer::from_slice(raw);
    let value = StrictJson::deserialize(&mut deserializer)
        .map_err(|error| DeltafinError::new(format!("invalid {label}: {error}")))?;
    deserializer
        .end()
        .map_err(|error| DeltafinError::new(format!("invalid trailing {label} data: {error}")))?;
    Ok(value.0)
}

fn io_error(operation: &str, path: &Path, error: std::io::Error) -> DeltafinError {
    DeltafinError::new(format!("{operation} {}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_is_the_exact_public_parameter_roster() {
        for artifact in DSPARK_ARTIFACTS {
            let schema = checkpoint_schema(artifact);
            assert_eq!(schema.len(), artifact.tensor_count, "{}", artifact.label);
            let elements = schema
                .values()
                .fold(0_u64, |sum, shape| sum + shape.iter().product::<u64>());
            assert_eq!(elements, artifact.parameter_count, "{}", artifact.label);
            assert_eq!(
                elements * 2 + 8 + artifact.header_bytes,
                artifact.checkpoint_bytes
            );
            assert_eq!(artifact.checkpoint_file().size, artifact.checkpoint_bytes);
            assert_eq!(
                schema
                    .keys()
                    .filter(|name| name.as_str() != EMBEDDING_TENSOR)
                    .count(),
                artifact.owned_tensor_count()
            );
        }
        // Both drafts expose the same 67 provider slots.
        assert_eq!(K3_DSPARK.owned_tensor_count(), K31_DSPARK.owned_tensor_count());
        assert_eq!(
            K31_DSPARK.owned_parameter_count(),
            K31_DSPARK.parameter_count
        );
    }

    #[test]
    fn each_target_has_its_own_draft_contract() {
        assert_eq!(DSparkArtifact::for_target(TargetModel::K3), &K3_DSPARK);
        assert_eq!(DSparkArtifact::for_target(TargetModel::K31Pro), &K31_DSPARK);
        assert_ne!(K3_DSPARK.directory, K31_DSPARK.directory);
        assert!(!K3_DSPARK.causal_query_block && K31_DSPARK.causal_query_block);
        let k31 = k31_config_document();
        assert_eq!(k31["dflash_config"]["causal"], true);
        assert_eq!(k31["num_attention_heads"], K31_DSPARK.config.attention_heads);
        assert_eq!(k31["markov_rank"], K31_DSPARK.config.markov_rank);
        assert_eq!(k31["mask_token_id"], K31_DSPARK.config.mask_token_id);
        assert_eq!(
            k31["target_layer_ids"],
            json!(K31_DSPARK.config.target_layers)
        );
        let k3 = k3_config_document();
        assert!(k3.get("dflash_config").is_none());
        assert_eq!(k3["target_layer_ids"], json!(K3_DSPARK.config.target_layers));
    }

    #[test]
    fn duplicate_json_keys_are_rejected_at_every_depth() {
        assert!(strict_json(br#"{"a":1,"a":2}"#, "test JSON").is_err());
        assert!(strict_json(br#"{"a":{"b":1,"b":2}}"#, "test JSON").is_err());
        assert!(strict_json(br#"{"a":[{"b":1,"b":2}]}"#, "test JSON").is_err());
        assert_eq!(
            strict_json(br#"{"a":[1,true,null]}"#, "test JSON").unwrap()["a"][0],
            1
        );
    }

    #[test]
    fn installed_official_config_and_header_are_admitted_without_tensor_runtime() {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .unwrap();
        for artifact in DSPARK_ARTIFACTS {
            let directory = repository.join(artifact.directory);
            if !directory.is_dir() {
                continue;
            }
            assert_eq!(
                DSparkConfig::load(&directory, artifact).unwrap(),
                artifact.config
            );
            let checkpoint = DSparkCheckpoint::open(&directory, artifact).unwrap();
            assert_eq!(checkpoint.tensors().len(), artifact.tensor_count);
            assert_eq!(checkpoint.data_start(), 8 + artifact.header_bytes);
            assert_eq!(
                checkpoint.owned_storage_bytes(),
                artifact.owned_parameter_count() * 2
            );
            assert_eq!(
                checkpoint
                    .tensor(EMBEDDING_TENSOR)
                    .map(|tensor| tensor.owned_by_dspark),
                artifact.has_embedding.then_some(false)
            );
            assert!(
                checkpoint
                    .tensor("layers.4.self_attn.q_b_proj.weight")
                    .is_some()
            );
            // The other draft's contract must refuse this directory.
            for other in DSPARK_ARTIFACTS {
                if other == artifact {
                    continue;
                }
                assert!(DSparkConfig::load(&directory, other).is_err());
                assert!(DSparkCheckpoint::open(&directory, other).is_err());
            }
        }
    }

    #[test]
    fn pinned_digests_decode_to_exact_sha256_width() {
        for artifact in DSPARK_ARTIFACTS {
            for file in &artifact.files {
                assert_eq!(digest_from_hex(file.sha256).unwrap().len(), 32);
            }
        }
        assert!(digest_from_hex("00").is_err());
        assert!(digest_from_hex(&"z".repeat(64)).is_err());
    }
}
