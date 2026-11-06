//! Immutable Kimi K3 and K3.1 source identities used by native setup and fetch commands.
//!
//! Native Deltafin needs only inert model metadata and tokenizer data.  It
//! deliberately does not download Moonshot's executable Python modeling or
//! tokenization modules into its production installation path.
//!
//! Each supported target checkpoint is one [`TargetSource`]: a pinned
//! repository revision, the exact bytes of its five inert metadata files, and
//! the exact bytes of the tensor inventory Deltafin derives from its 96
//! Safetensors headers.  An installation is identified by which of these pin
//! sets its authenticated inventory matches; nothing is inferred from names.

use crate::error::{DeltafinError, Result};
use crate::packfile::Digest;

pub const DEFAULT_HF_HOST: &str = "huggingface.co";

/// A target checkpoint Deltafin can run exactly.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum TargetModel {
    /// `moonshotai/Kimi-K3`: 69 KDA + 24 dense Gated MLA layers.
    K3,
    /// `moonshotai/Kimi-K3.1-Pro`: the same tensors plus a DSA indexer on
    /// each of the 24 full-attention layers.
    K31Pro,
}

impl TargetModel {
    pub const fn source(self) -> &'static TargetSource {
        match self {
            Self::K3 => &K3_SOURCE,
            Self::K31Pro => &K31_PRO_SOURCE,
        }
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct PinnedMetadataFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: Digest,
}

#[derive(Debug, Eq, PartialEq)]
pub struct TargetSource {
    pub model: TargetModel,
    /// Human-readable name for diagnostics.
    pub label: &'static str,
    /// The `--target` spelling accepted by setup commands.
    pub cli_name: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub default_hf_path: &'static str,
    /// The root `model_type` of the pinned `config.json`.
    pub model_type: &'static str,
    pub metadata_files: [PinnedMetadataFile; 5],
    pub inventory_bytes: u64,
    pub inventory_tensors: usize,
    pub inventory_sha256: Digest,
    /// Canonical bytes of every non-expert tensor (the resident spine),
    /// re-derived from the authenticated inventory and checked against this.
    pub resident_weight_bytes: u64,
}

pub const K3_SOURCE: TargetSource = TargetSource {
    model: TargetModel::K3,
    label: "Kimi K3",
    cli_name: "k3",
    repository: "moonshotai/Kimi-K3",
    revision: "c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721",
    default_hf_path: "/moonshotai/Kimi-K3/resolve/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721/",
    model_type: "kimi_k3",
    metadata_files: [
        PinnedMetadataFile {
            name: "LICENSE",
            size: 3_065,
            sha256: digest([
                0x20, 0xc7, 0x97, 0xce, 0x19, 0xaf, 0x0c, 0x17, 0xde, 0x52, 0xc6, 0xaf, 0xb1, 0x44,
                0x64, 0x47, 0x68, 0xa5, 0x91, 0xc5, 0x21, 0x65, 0x5f, 0x5e, 0xbf, 0x57, 0x12, 0xc9,
                0x85, 0x0f, 0x28, 0x87,
            ]),
        },
        PinnedMetadataFile {
            name: "config.json",
            size: 7_006,
            sha256: digest([
                0x97, 0x10, 0xe1, 0x21, 0xa5, 0x8d, 0x03, 0xac, 0x92, 0xc8, 0xd6, 0xda, 0x28, 0x7a,
                0x19, 0x54, 0x19, 0x94, 0x31, 0x9a, 0xfb, 0xbe, 0x6d, 0x62, 0x02, 0xaf, 0x00, 0x1f,
                0xfd, 0x37, 0x92, 0x13,
            ]),
        },
        PinnedMetadataFile {
            name: "generation_config.json",
            size: 53,
            sha256: digest([
                0xc6, 0x64, 0x8c, 0x25, 0xe9, 0x70, 0x5a, 0xf7, 0xfb, 0xa8, 0x84, 0x7e, 0x24, 0x38,
                0x40, 0xd2, 0x1b, 0x5c, 0xc6, 0x3d, 0xde, 0xb6, 0x29, 0x7f, 0x75, 0x0a, 0x7d, 0xdb,
                0xb6, 0xa0, 0x28, 0x36,
            ]),
        },
        PinnedMetadataFile {
            name: "tokenizer_config.json",
            size: 3_478,
            sha256: digest([
                0x5d, 0x08, 0x03, 0xc9, 0x4d, 0xb9, 0xcd, 0x78, 0x76, 0x34, 0x99, 0xe0, 0x95, 0x6c,
                0x95, 0xfd, 0x5a, 0x22, 0x5c, 0x14, 0xa7, 0x27, 0xe5, 0xa6, 0xcf, 0x5d, 0xb3, 0xf9,
                0x6f, 0x01, 0x0a, 0x6e,
            ]),
        },
        PinnedMetadataFile {
            name: "tiktoken.model",
            size: 2_795_286,
            sha256: digest([
                0xb6, 0xc4, 0x97, 0xa7, 0x46, 0x9b, 0x33, 0xce, 0xd9, 0xc3, 0x8a, 0xfb, 0x1a, 0xd6,
                0xe4, 0x7f, 0x03, 0xf5, 0xe5, 0xdc, 0x05, 0xf1, 0x59, 0x30, 0x79, 0x92, 0x10, 0xec,
                0x05, 0x0c, 0x51, 0x03,
            ]),
        },
    ],
    inventory_bytes: 108_581_016,
    inventory_tensors: 497_220,
    inventory_sha256: [
        0xb2, 0x87, 0xe9, 0x65, 0x9a, 0xfb, 0xfd, 0x36, 0x1b, 0x14, 0x85, 0x72, 0x1a, 0x67, 0x03,
        0xa5, 0xbc, 0x55, 0xbb, 0x83, 0x99, 0xed, 0x07, 0x4a, 0x1e, 0x5a, 0x29, 0x80, 0x39, 0x58,
        0xb4, 0x25,
    ],
    resident_weight_bytes: 114_404_258_816,
};

/// Kimi K3.1 Pro at the revision whose 96 headers were audited on
/// 2026-11-06: all 497,220 K3 tensors keep their names, dtypes and shapes,
/// and 120 BF16 `self_attn.indexer.*` tensors are added on the 24
/// full-attention layers.  `tiktoken.model` and `generation_config.json` are
/// byte-identical to K3's.
pub const K31_PRO_SOURCE: TargetSource = TargetSource {
    model: TargetModel::K31Pro,
    label: "Kimi K3.1 Pro",
    cli_name: "k3.1",
    repository: "moonshotai/Kimi-K3.1-Pro",
    revision: "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
    default_hf_path: "/moonshotai/Kimi-K3.1-Pro/resolve/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e/",
    model_type: "kimi_k31",
    metadata_files: [
        PinnedMetadataFile {
            name: "LICENSE",
            size: 3_077,
            sha256: digest([
                0xda, 0x05, 0xc3, 0x56, 0xf7, 0x73, 0xd2, 0x2a, 0x0e, 0x1c, 0x6d, 0xe3, 0x90, 0xf2,
                0x80, 0x30, 0x4d, 0x7c, 0xee, 0x6e, 0xb5, 0x6f, 0xa1, 0x61, 0xaa, 0x78, 0x9d, 0x30,
                0xde, 0xdb, 0xa6, 0x3b,
            ]),
        },
        PinnedMetadataFile {
            name: "config.json",
            size: 7_303,
            sha256: digest([
                0xd9, 0x50, 0x37, 0x63, 0x1e, 0x3f, 0x23, 0xbf, 0x52, 0x7a, 0x9f, 0x47, 0x6f, 0x25,
                0x20, 0x9b, 0x23, 0x1b, 0x46, 0x85, 0x3a, 0x84, 0x87, 0x7b, 0x9c, 0x56, 0xd5, 0x67,
                0x2b, 0x8d, 0x12, 0x02,
            ]),
        },
        PinnedMetadataFile {
            name: "generation_config.json",
            size: 53,
            sha256: digest([
                0xc6, 0x64, 0x8c, 0x25, 0xe9, 0x70, 0x5a, 0xf7, 0xfb, 0xa8, 0x84, 0x7e, 0x24, 0x38,
                0x40, 0xd2, 0x1b, 0x5c, 0xc6, 0x3d, 0xde, 0xb6, 0x29, 0x7f, 0x75, 0x0a, 0x7d, 0xdb,
                0xb6, 0xa0, 0x28, 0x36,
            ]),
        },
        PinnedMetadataFile {
            name: "tokenizer_config.json",
            size: 3_448,
            sha256: digest([
                0x9f, 0xc3, 0x22, 0x18, 0x1b, 0x8e, 0xc4, 0x42, 0x36, 0xe1, 0x48, 0x91, 0x6a, 0xea,
                0x4b, 0x6c, 0x24, 0x67, 0xb6, 0x6d, 0xed, 0x7b, 0xfa, 0xff, 0x0e, 0xfe, 0x62, 0x3a,
                0xd7, 0x50, 0xb8, 0x52,
            ]),
        },
        PinnedMetadataFile {
            name: "tiktoken.model",
            size: 2_795_286,
            sha256: digest([
                0xb6, 0xc4, 0x97, 0xa7, 0x46, 0x9b, 0x33, 0xce, 0xd9, 0xc3, 0x8a, 0xfb, 0x1a, 0xd6,
                0xe4, 0x7f, 0x03, 0xf5, 0xe5, 0xdc, 0x05, 0xf1, 0x59, 0x30, 0x79, 0x92, 0x10, 0xec,
                0x05, 0x0c, 0x51, 0x03,
            ]),
        },
    ],
    inventory_bytes: 108_605_630,
    inventory_tensors: 497_340,
    inventory_sha256: [
            0x41, 0x07, 0x0f, 0x1d, 0xc3, 0xd5, 0xec, 0x2c, 0xff, 0x44, 0x36, 0x03, 0x35, 0xbd,
            0xa1, 0x57, 0xff, 0xf2, 0x64, 0xe8, 0xda, 0x5e, 0x9f, 0xd5, 0x2c, 0x65, 0xe7, 0xbb,
            0x63, 0x34, 0x53, 0x47,
    ],
    // K3's spine plus 357,052,416 bytes of DSA indexer projections.
    resident_weight_bytes: 114_761_311_232,
};

pub const TARGET_SOURCES: [&TargetSource; 2] = [&K3_SOURCE, &K31_PRO_SOURCE];

const fn digest(bytes: [u8; 32]) -> Digest {
    bytes
}

impl TargetSource {
    /// The source whose pinned inventory has exactly this size and digest.
    pub fn for_inventory(bytes: u64, sha256: &Digest) -> Option<&'static Self> {
        TARGET_SOURCES
            .into_iter()
            .find(|source| source.inventory_bytes == bytes && &source.inventory_sha256 == sha256)
    }

    /// The source whose pinned inventory has exactly this size.
    pub fn for_inventory_size(bytes: u64) -> Option<&'static Self> {
        TARGET_SOURCES
            .into_iter()
            .find(|source| source.inventory_bytes == bytes)
    }

    pub fn for_model_type(model_type: &str) -> Option<&'static Self> {
        TARGET_SOURCES
            .into_iter()
            .find(|source| source.model_type == model_type)
    }

    pub fn for_cli_name(name: &str) -> Result<&'static Self> {
        TARGET_SOURCES
            .into_iter()
            .find(|source| source.cli_name == name)
            .ok_or_else(|| {
                let known: Vec<_> = TARGET_SOURCES.iter().map(|source| source.cli_name).collect();
                DeltafinError::new(format!(
                    "unknown target model {name:?}; expected one of {}",
                    known.join(", ")
                ))
            })
    }

    /// Combined payload bytes of the metadata files and the inventory.
    pub fn exact_payload_bytes(&self) -> u64 {
        self.metadata_files.iter().map(|spec| spec.size).sum::<u64>() + self.inventory_bytes
    }

    /// HTTPS base URL for this revision.  `K3_HF_HOST` and `K3_HF_PATH`
    /// override the host and path for a private mirror.
    pub fn base_url(&self) -> Result<String> {
        let host = std::env::var("K3_HF_HOST").unwrap_or_else(|_| DEFAULT_HF_HOST.into());
        let path = std::env::var("K3_HF_PATH").unwrap_or_else(|_| self.default_hf_path.into());
        base_url_from(&host, &path)
    }

    pub fn metadata_url(&self, base: &str, name: &str) -> Result<String> {
        if !self.metadata_files.iter().any(|spec| spec.name == name) {
            return Err(DeltafinError::new(format!(
                "metadata file {name:?} is outside the native {} allowlist",
                self.label
            )));
        }
        Ok(format!("{base}{name}?download=true"))
    }
}


pub fn base_url_from(host: &str, path: &str) -> Result<String> {
    let host = host.trim();
    if host.is_empty()
        || host.bytes().any(|byte| {
            byte.is_ascii_whitespace()
                || byte.is_ascii_control()
                || matches!(byte, b'/' | b'\\' | b'?' | b'#' | b'@')
        })
    {
        return Err(DeltafinError::new(
            "K3_HF_HOST must be one HTTPS host with no scheme, path, userinfo, or control characters",
        ));
    }
    let mut path = path.trim().to_owned();
    if path
        .bytes()
        .any(|byte| byte.is_ascii_control() || matches!(byte, b'\\' | b'?' | b'#'))
    {
        return Err(DeltafinError::new(
            "K3_HF_PATH must be an absolute URL path without query, fragment, backslash, or control characters",
        ));
    }
    if !path.starts_with('/') {
        path.insert(0, '/');
    }
    if !path.ends_with('/') {
        path.push('/');
    }
    if path
        .split('/')
        .any(|component| matches!(component, "." | ".."))
    {
        return Err(DeltafinError::new(
            "K3_HF_PATH cannot contain dot path components",
        ));
    }
    Ok(format!("https://{host}{path}"))
}

pub fn shard_name(one_based: usize) -> Result<String> {
    if !(1..=crate::inventory::SHARD_COUNT).contains(&one_based) {
        return Err(DeltafinError::new(format!(
            "K3 shard number {one_based} is outside 1..={} ",
            crate::inventory::SHARD_COUNT
        )));
    }
    Ok(format!("model-{one_based:05}-of-000096.safetensors"))
}

pub fn shard_url(base: &str, one_based: usize) -> Result<String> {
    Ok(format!("{base}{}?download=true", shard_name(one_based)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_default_and_explicit_mirror_are_https_only() {
        for source in TARGET_SOURCES {
            assert_eq!(
                base_url_from(DEFAULT_HF_HOST, source.default_hf_path).unwrap(),
                format!("https://{DEFAULT_HF_HOST}{}", source.default_hf_path)
            );
            assert!(source.default_hf_path.contains(source.revision));
            assert!(source.default_hf_path.starts_with(&format!("/{}/", source.repository)));
        }
        assert_eq!(
            base_url_from("mirror.example:8443", "private/k3").unwrap(),
            "https://mirror.example:8443/private/k3/"
        );
        for (host, path) in [
            ("https://evil.example", "/x"),
            ("user@evil.example", "/x"),
            ("evil.example/path", "/x"),
            ("good.example", "/../x"),
            ("good.example", "/x?token=secret"),
            ("good.example\n--output", "/x"),
        ] {
            assert!(
                base_url_from(host, path).is_err(),
                "accepted {host:?} {path:?}"
            );
        }
    }

    #[test]
    fn metadata_and_shard_names_are_fixed_allowlists() {
        for source in TARGET_SOURCES {
            let base = base_url_from(DEFAULT_HF_HOST, source.default_hf_path).unwrap();
            assert!(
                source
                    .metadata_url(&base, "config.json")
                    .unwrap()
                    .contains(source.revision)
            );
            assert!(source.metadata_url(&base, "modeling_kimi_k3.py").is_err());
            assert!(source.metadata_url(&base, "configuration_kimi_k3.py").is_err());
        }
        assert_eq!(shard_name(96).unwrap(), "model-00096-of-000096.safetensors");
        assert!(shard_name(0).is_err());
        assert!(shard_name(97).is_err());
    }

    #[test]
    fn every_target_is_identified_by_exactly_one_pin_set() {
        for source in TARGET_SOURCES {
            assert_eq!(source.model.source(), source);
            assert_eq!(
                TargetSource::for_inventory(source.inventory_bytes, &source.inventory_sha256),
                Some(source)
            );
            assert_eq!(TargetSource::for_inventory_size(source.inventory_bytes), Some(source));
            assert_eq!(TargetSource::for_model_type(source.model_type), Some(source));
            assert_eq!(TargetSource::for_cli_name(source.cli_name).unwrap(), source);
            let names: Vec<_> = source.metadata_files.iter().map(|spec| spec.name).collect();
            assert_eq!(
                names,
                [
                    "LICENSE",
                    "config.json",
                    "generation_config.json",
                    "tokenizer_config.json",
                    "tiktoken.model"
                ]
            );
        }
        assert_ne!(K3_SOURCE.inventory_sha256, K31_PRO_SOURCE.inventory_sha256);
        assert_ne!(K3_SOURCE.inventory_bytes, K31_PRO_SOURCE.inventory_bytes);
        // A K3 size paired with the K3.1 digest is neither checkpoint.
        assert_eq!(
            TargetSource::for_inventory(K3_SOURCE.inventory_bytes, &K31_PRO_SOURCE.inventory_sha256),
            None
        );
        assert!(TargetSource::for_cli_name("k3.2").is_err());
        assert_eq!(TargetSource::for_model_type("kimi_k32"), None);
    }

    #[test]
    fn k31_shares_the_audited_k3_tokenizer_bytes() {
        let file = |source: &TargetSource, name: &str| {
            *source
                .metadata_files
                .iter()
                .find(|spec| spec.name == name)
                .unwrap()
        };
        for name in ["tiktoken.model", "generation_config.json"] {
            assert_eq!(file(&K3_SOURCE, name), file(&K31_PRO_SOURCE, name), "{name}");
        }
        assert_eq!(
            K31_PRO_SOURCE.inventory_tensors - K3_SOURCE.inventory_tensors,
            24 * 5,
            "K3.1 adds five indexer tensors on each of the 24 full-attention layers"
        );
    }

    #[test]
    #[ignore = "reads the installed native K3 or K3.1 metadata files"]
    fn installed_native_metadata_matches_every_pin() {
        let metadata = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../k3-meta");
        let config = std::fs::read(metadata.join("config.json")).unwrap();
        let source = TARGET_SOURCES
            .into_iter()
            .find(|source| {
                source.metadata_files[1].sha256 == crate::packfile::digest_bytes(&config)
            })
            .expect("installed config.json matches no pinned target");
        for spec in source.metadata_files {
            let raw = std::fs::read(metadata.join(spec.name)).unwrap();
            assert_eq!(raw.len() as u64, spec.size, "{} size", spec.name);
            assert_eq!(
                crate::packfile::digest_bytes(&raw),
                spec.sha256,
                "{} SHA",
                spec.name
            );
        }
    }
}
