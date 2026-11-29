//! `.fwb` (FireWeb Binary) format specification and zero-copy tensor metadata.
//!
//! Designed for 64-byte cache-line & 4096-byte page alignment so tensors can be
//! mmap'd directly into host RAM, locked for async PCIe DMA, or sliced by
//! CPU AVX2 kernels without deserialization overhead.

use std::collections::HashMap;

pub const FWB_MAGIC: [u8; 4] = *b"FWB1";
pub const FWB_VERSION: u32 = 1;
pub const FWB_ALIGNMENT: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QuantFormat {
    F16 = 0,
    Q8_0 = 1,
    Q6K = 2,
    Q4KM = 3,
}

impl QuantFormat {
    /// Average bits per weight including block scales/mins.
    pub fn bits_per_weight(self) -> f64 {
        match self {
            QuantFormat::F16 => 16.0,
            QuantFormat::Q8_0 => 8.5,   // 32 weights: 32B + 2B fp16 scale
            QuantFormat::Q6K => 6.5625, // 256 weights: 210B
            QuantFormat::Q4KM => 4.85,  // 256 weights: ~155B
        }
    }

    /// Estimate byte size for `num_elements` weights.
    pub fn byte_size(self, num_elements: u64) -> u64 {
        ((num_elements as f64) * self.bits_per_weight() / 8.0).ceil() as u64
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::F16),
            1 => Some(Self::Q8_0),
            2 => Some(Self::Q6K),
            3 => Some(Self::Q4KM),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TensorRole {
    Embedding = 0,
    Norm = 1,
    AttentionQKV = 2,
    AttentionOut = 3,
    RouterGate = 4,
    SharedExpert = 5,
    RoutedExpert = 6,
    DenseFFN = 7,
    LmHead = 8,
}

impl TensorRole {
    /// Static priority score for VRAM residency (higher = hotter / more bandwidth-sensitive).
    pub fn base_residency_priority(self) -> u32 {
        match self {
            TensorRole::Norm => 1000,
            TensorRole::RouterGate => 950,
            TensorRole::AttentionQKV => 900,
            TensorRole::AttentionOut => 890,
            TensorRole::SharedExpert => 800,
            TensorRole::LmHead => 740,
            TensorRole::RoutedExpert => 500, // modulated dynamically by LFU/LRU hit rate
            TensorRole::DenseFFN => 300,
            // Embedding is an O(1) single-row lookup (~4-9 KB/tok), so keep it in RAM to save 300MB-1.2GB VRAM!
            TensorRole::Embedding => 100,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FwbTensorDesc {
    pub name: String,
    pub layer_idx: Option<u32>,
    pub expert_idx: Option<u32>,
    pub role: TensorRole,
    pub quant: QuantFormat,
    pub shape: Vec<u64>,
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

impl FwbTensorDesc {
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub name: String,
    pub num_layers: u32,
    pub hidden_dim: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub intermediate_dim: u32,
    /// MoE configuration (None for dense models).
    pub moe: Option<MoeConfig>,
}

#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub num_routed_experts: u32,
    pub active_experts_per_token: u32,
    pub num_shared_experts: u32,
    pub expert_intermediate_dim: u32,
}

/// In-memory representation of a `.fwb` file header + tensor directory.
#[derive(Debug, Clone)]
pub struct FwbModel {
    pub config: ModelConfig,
    pub tensors: Vec<FwbTensorDesc>,
    pub total_weight_bytes: u64,
    pub by_layer: HashMap<u32, Vec<usize>>,
}

impl FwbModel {
    /// Serialize the `.fwb` binary header & tensor directory to bytes (aligned to 4096B).
    pub fn encode_header(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&FWB_MAGIC);
        buf.extend_from_slice(&FWB_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.config.num_layers.to_le_bytes());
        buf.extend_from_slice(&self.config.hidden_dim.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.total_weight_bytes.to_le_bytes());

        for t in &self.tensors {
            let name_bytes = t.name.as_bytes();
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.push(t.role as u8);
            buf.push(t.quant as u8);
            buf.extend_from_slice(&t.layer_idx.unwrap_or(u32::MAX).to_le_bytes());
            buf.extend_from_slice(&t.expert_idx.unwrap_or(u32::MAX).to_le_bytes());
            buf.extend_from_slice(&t.offset_bytes.to_le_bytes());
            buf.extend_from_slice(&t.size_bytes.to_le_bytes());
        }

        // Pad header to 4096-byte page boundary for zero-copy mmap.
        let rem = buf.len() % (FWB_ALIGNMENT as usize);
        if rem != 0 {
            buf.resize(buf.len() + (FWB_ALIGNMENT as usize - rem), 0);
        }
        buf
    }

    /// Build a realistic `.fwb` model descriptor for a 27B Dense model (Gemma-2-27B class).
    pub fn synthetic_dense_27b(ffn_quant: QuantFormat, attn_quant: QuantFormat) -> Self {
        let config = ModelConfig {
            name: "FireWeb-Dense-27B".into(),
            num_layers: 46,
            hidden_dim: 4608,
            num_heads: 32,
            num_kv_heads: 16,
            head_dim: 128,
            vocab_size: 256_000,
            intermediate_dim: 36_864,
            moe: None,
        };
        Self::build_tensors(config, attn_quant, ffn_quant)
    }

    /// Build a realistic `.fwb` model descriptor for a 30B-A3B MoE model (Qwen3-30B-A3B class).
    pub fn synthetic_moe_30b_a3b(expert_quant: QuantFormat, attn_quant: QuantFormat) -> Self {
        let config = ModelConfig {
            name: "FireWeb-MoE-30B-A3B".into(),
            num_layers: 48,
            hidden_dim: 2048,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            vocab_size: 151_936,
            intermediate_dim: 6144,
            moe: Some(MoeConfig {
                num_routed_experts: 128,
                active_experts_per_token: 8,
                num_shared_experts: 1,
                expert_intermediate_dim: 768,
            }),
        };
        Self::build_tensors(config, attn_quant, expert_quant)
    }

    fn build_tensors(
        config: ModelConfig,
        attn_quant: QuantFormat,
        ffn_quant: QuantFormat,
    ) -> Self {
        let mut tensors = Vec::new();
        let mut offset = FWB_ALIGNMENT;
        let mut by_layer: HashMap<u32, Vec<usize>> = HashMap::new();

        let mut push_tensor = |name: String,
                               layer_idx: Option<u32>,
                               expert_idx: Option<u32>,
                               role: TensorRole,
                               quant: QuantFormat,
                               shape: Vec<u64>| {
            let elems: u64 = shape.iter().product();
            let raw_bytes = quant.byte_size(elems);
            let aligned_bytes = (raw_bytes + 63) & !63; // 64-byte cache-line aligned
            let idx = tensors.len();
            tensors.push(FwbTensorDesc {
                name,
                layer_idx,
                expert_idx,
                role,
                quant,
                shape,
                offset_bytes: offset,
                size_bytes: aligned_bytes,
            });
            if let Some(l) = layer_idx {
                by_layer.entry(l).or_default().push(idx);
            }
            offset += aligned_bytes;
        };

        // Token embedding & LM head
        push_tensor(
            "model.embed_tokens.weight".into(),
            None,
            None,
            TensorRole::Embedding,
            attn_quant,
            vec![config.vocab_size as u64, config.hidden_dim as u64],
        );

        let d = config.hidden_dim as u64;
        let q_dim = (config.num_heads * config.head_dim) as u64;
        let kv_dim = (config.num_kv_heads * config.head_dim) as u64;

        for l in 0..config.num_layers {
            push_tensor(
                format!("layers.{l}.input_layernorm.weight"),
                Some(l),
                None,
                TensorRole::Norm,
                QuantFormat::F16,
                vec![d],
            );
            push_tensor(
                format!("layers.{l}.self_attn.qkv_proj.weight"),
                Some(l),
                None,
                TensorRole::AttentionQKV,
                attn_quant,
                vec![q_dim + 2 * kv_dim, d],
            );
            push_tensor(
                format!("layers.{l}.self_attn.o_proj.weight"),
                Some(l),
                None,
                TensorRole::AttentionOut,
                attn_quant,
                vec![d, q_dim],
            );
            push_tensor(
                format!("layers.{l}.post_attention_layernorm.weight"),
                Some(l),
                None,
                TensorRole::Norm,
                QuantFormat::F16,
                vec![d],
            );

            if let Some(ref moe) = config.moe {
                push_tensor(
                    format!("layers.{l}.mlp.gate.weight"),
                    Some(l),
                    None,
                    TensorRole::RouterGate,
                    QuantFormat::F16,
                    vec![moe.num_routed_experts as u64, d],
                );
                for s in 0..moe.num_shared_experts {
                    push_tensor(
                        format!("layers.{l}.mlp.shared_expert.{s}.weight"),
                        Some(l),
                        None,
                        TensorRole::SharedExpert,
                        attn_quant,
                        vec![3 * (moe.expert_intermediate_dim as u64), d],
                    );
                }
                for e in 0..moe.num_routed_experts {
                    push_tensor(
                        format!("layers.{l}.mlp.experts.{e}.weight"),
                        Some(l),
                        Some(e),
                        TensorRole::RoutedExpert,
                        ffn_quant,
                        vec![3 * (moe.expert_intermediate_dim as u64), d],
                    );
                }
            } else {
                // Dense SwiGLU FFN (gate + up + down)
                push_tensor(
                    format!("layers.{l}.mlp.swiglu.weight"),
                    Some(l),
                    None,
                    TensorRole::DenseFFN,
                    ffn_quant,
                    vec![3 * (config.intermediate_dim as u64), d],
                );
            }
        }

        push_tensor(
            "lm_head.weight".into(),
            None,
            None,
            TensorRole::LmHead,
            attn_quant,
            vec![config.vocab_size as u64, d],
        );

        let total_weight_bytes = offset - FWB_ALIGNMENT;
        Self {
            config,
            tensors,
            total_weight_bytes,
            by_layer,
        }
    }
}
