//! Streaming GGUF v3 parser (header, metadata KV, tokenizer, tensor info, MoE metadata).
//!
//! Reads only headers, metadata, and tensor descriptors into memory; tensor
//! payloads remain on disk and are streamed on demand.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufReader, Read, Seek};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12, // Used by Q4_K_M / Q4_K_S
    Q5K = 13,
    Q6K = 14, // Used by Q6_K
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Q4FwbMrp = 100,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            100 => Self::Q4FwbMrp,
            other => Self::Unknown(other),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Q4FwbMrp => 100,
            Self::Unknown(v) => v,
        }
    }

    /// Returns `(block_elements, block_bytes)` for GGML tensor size calculation.
    pub fn block_geometry(self) -> io::Result<(u64, u64)> {
        match self {
            Self::F32 => Ok((1, 4)),
            Self::F16 | Self::Bf16 => Ok((1, 2)),
            Self::F64 => Ok((1, 8)),
            Self::I8 => Ok((1, 1)),
            Self::I16 => Ok((1, 2)),
            Self::I32 => Ok((1, 4)),
            Self::I64 => Ok((1, 8)),
            Self::Q4_0 => Ok((32, 18)),
            Self::Q4_1 => Ok((32, 20)),
            Self::Q5_0 => Ok((32, 22)),
            Self::Q5_1 => Ok((32, 24)),
            Self::Q8_0 => Ok((32, 34)),
            Self::Q8_1 => Ok((32, 36)),
            Self::Q2K => Ok((256, 84)),
            Self::Q3K => Ok((256, 110)),
            Self::Q4K => Ok((256, 144)),
            Self::Q5K => Ok((256, 176)),
            Self::Q6K => Ok((256, 210)),
            Self::Q8K => Ok((256, 292)),
            Self::Iq2Xxs => Ok((256, 66)),
            Self::Iq2Xs => Ok((256, 74)),
            Self::Iq3Xxs => Ok((256, 98)),
            Self::Iq1S => Ok((256, 50)),
            Self::Iq4Nl => Ok((32, 18)),
            Self::Iq3S => Ok((256, 110)),
            Self::Iq2S => Ok((256, 82)),
            Self::Iq4Xs => Ok((256, 136)),
            Self::Iq1M => Ok((256, 56)),
            Self::Q4FwbMrp => Ok((256, 144)),
            Self::Unknown(id) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGML tensor type id: {id}"),
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Q4FwbMrp => "Q4_FWB_MRP",
            Self::Unknown(_) => "UNKNOWN",
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "UNKNOWN({id})"),
            _ => f.write_str(self.name()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(v as u64),
            Self::Uint16(v) => Some(v as u64),
            Self::Uint32(v) => Some(v as u64),
            Self::Uint64(v) => Some(v),
            Self::Int8(v) if v >= 0 => Some(v as u64),
            Self::Int16(v) if v >= 0 => Some(v as u64),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn type_id(&self) -> u32 {
        match self {
            Self::Uint8(_) => 0,
            Self::Int8(_) => 1,
            Self::Uint16(_) => 2,
            Self::Int16(_) => 3,
            Self::Uint32(_) => 4,
            Self::Int32(_) => 5,
            Self::Float32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::Uint64(_) => 10,
            Self::Int64(_) => 11,
            Self::Float64(_) => 12,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: [u64; 4],
    pub ggml_type: GgmlType,
    /// Offset relative to `tensor_data_offset` in the GGUF file.
    pub relative_offset: u64,
    /// Computed byte size of the tensor payload.
    pub byte_size: u64,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> u64 {
        let mut total = 1u64;
        let nd = (self.n_dims as usize).min(4);
        for d in &self.dims[..nd] {
            total = total.saturating_mul(*d);
        }
        if nd == 0 { 0 } else { total }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MoeMetadata {
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_shared_count: u32,
    pub expert_feed_forward_length: u32,
    pub expert_shared_feed_forward_length: u32,
}

#[derive(Debug, Clone, Default)]
pub struct ModelMetadataSummary {
    pub architecture: String,
    pub model_name: String,
    pub context_length: u32,
    pub embedding_length: u32,
    pub block_count: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub feed_forward_length: u32,
    pub vocab_size: u32,
    pub alignment: u64,
    pub moe: MoeMetadata,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub metadata: Vec<(String, GgufMetadataValue)>,
    pub metadata_map: HashMap<String, usize>,
    pub tensors: Vec<GgufTensorInfo>,
    pub tensor_data_offset: u64,
    pub summary: ModelMetadataSummary,
}

impl GgufFile {
    /// Parses GGUF v2/v3 headers, metadata, and tensor descriptors without loading tensor data.
    pub fn parse<R: Read + Seek>(reader: &mut R) -> io::Result<Self> {
        let mut br = BufReader::with_capacity(256 * 1024, reader);
        let mut magic = [0u8; 4];
        br.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid GGUF magic: {:?}", magic),
            ));
        }

        let version = read_u32(&mut br)?;
        if version < 2 || version > 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGUF version: {version} (expected 2 or 3)"),
            ));
        }

        let tensor_count = read_u64(&mut br)?;
        let kv_count = read_u64(&mut br)?;

        let mut metadata = Vec::with_capacity(kv_count.min(4096) as usize);
        let mut metadata_map = HashMap::with_capacity(kv_count.min(4096) as usize);

        for i in 0..kv_count {
            let key = read_gguf_string(&mut br)?;
            let val_type = read_u32(&mut br)?;
            let val = read_gguf_value(&mut br, val_type)?;
            metadata_map.insert(key.clone(), i as usize);
            metadata.push((key, val));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(65536) as usize);
        for _ in 0..tensor_count {
            let name = read_gguf_string(&mut br)?;
            let n_dims = read_u32(&mut br)?;
            if n_dims > 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Tensor '{name}' has n_dims={n_dims} > 4"),
                ));
            }
            let mut dims = [1u64; 4];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = read_u64(&mut br)?;
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut br)?);
            let relative_offset = read_u64(&mut br)?;

            let mut info = GgufTensorInfo {
                name,
                n_dims,
                dims,
                ggml_type,
                relative_offset,
                byte_size: 0,
            };
            let elems = info.num_elements();
            let (block_elems, block_bytes) = ggml_type.block_geometry()?;
            if elems % block_elems != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Tensor '{}' element count ({elems}) not divisible by block size ({block_elems}) for {}",
                        info.name, ggml_type
                    ),
                ));
            }
            info.byte_size = (elems / block_elems) * block_bytes;
            tensors.push(info);
        }

        let header_end = br.stream_position()?;
        let alignment = metadata_map
            .get("general.alignment")
            .and_then(|&idx| metadata[idx].1.as_u64())
            .filter(|&a| a.is_power_of_two() && a >= 1)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let tensor_data_offset = align_up(header_end, alignment);

        let summary = build_summary(&metadata, &metadata_map, alignment);

        Ok(Self {
            version,
            tensor_count,
            kv_count,
            metadata,
            metadata_map,
            tensors,
            tensor_data_offset,
            summary,
        })
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufMetadataValue> {
        self.metadata_map.get(key).map(|&idx| &self.metadata[idx].1)
    }
}

fn build_summary(
    metadata: &[(String, GgufMetadataValue)],
    map: &HashMap<String, usize>,
    alignment: u64,
) -> ModelMetadataSummary {
    let get = |k: &str| map.get(k).map(|&i| &metadata[i].1);
    let arch = get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let model_name = get("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or("unnamed")
        .to_string();

    let arch_u32 = |suffix: &str| -> u32 {
        let key = format!("{arch}.{suffix}");
        get(&key).and_then(|v| v.as_u32()).unwrap_or(0)
    };

    let vocab_size = get("tokenizer.ggml.tokens")
        .and_then(|v| match v {
            GgufMetadataValue::Array(arr) => Some(arr.len() as u32),
            _ => None,
        })
        .unwrap_or_else(|| arch_u32("vocab_size"));

    let head_count = arch_u32("attention.head_count");
    let head_count_kv = {
        let kv = arch_u32("attention.head_count_kv");
        if kv == 0 { head_count } else { kv }
    };

    ModelMetadataSummary {
        architecture: arch.clone(),
        model_name,
        context_length: arch_u32("context_length"),
        embedding_length: arch_u32("embedding_length"),
        block_count: arch_u32("block_count"),
        head_count,
        head_count_kv,
        feed_forward_length: arch_u32("feed_forward_length"),
        vocab_size,
        alignment,
        moe: MoeMetadata {
            expert_count: arch_u32("expert_count"),
            expert_used_count: arch_u32("expert_used_count"),
            expert_shared_count: arch_u32("expert_shared_count"),
            expert_feed_forward_length: arch_u32("expert_feed_forward_length"),
            expert_shared_feed_forward_length: arch_u32("expert_shared_feed_forward_length"),
        },
    }
}

#[inline]
pub fn align_up(offset: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return offset;
    }
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
fn read_i8<R: Read>(r: &mut R) -> io::Result<i8> {
    Ok(read_u8(r)? as i8)
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_i16<R: Read>(r: &mut R) -> io::Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

#[inline]
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

#[inline]
fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

#[inline]
fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GGUF string length too large: {len}"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("Invalid UTF-8: {e}")))
}

fn read_gguf_value<R: Read>(r: &mut R, val_type: u32) -> io::Result<GgufMetadataValue> {
    match val_type {
        0 => Ok(GgufMetadataValue::Uint8(read_u8(r)?)),
        1 => Ok(GgufMetadataValue::Int8(read_i8(r)?)),
        2 => Ok(GgufMetadataValue::Uint16(read_u16(r)?)),
        3 => Ok(GgufMetadataValue::Int16(read_i16(r)?)),
        4 => Ok(GgufMetadataValue::Uint32(read_u32(r)?)),
        5 => Ok(GgufMetadataValue::Int32(read_i32(r)?)),
        6 => Ok(GgufMetadataValue::Float32(read_f32(r)?)),
        7 => Ok(GgufMetadataValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufMetadataValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            if count > 16 * 1024 * 1024 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("GGUF array count too large: {count}"),
                ));
            }
            let mut items = Vec::with_capacity(count.min(65536));
            for _ in 0..count {
                items.push(read_gguf_value(r, elem_type)?);
            }
            Ok(GgufMetadataValue::Array(items))
        }
        10 => Ok(GgufMetadataValue::Uint64(read_u64(r)?)),
        11 => Ok(GgufMetadataValue::Int64(read_i64(r)?)),
        12 => Ok(GgufMetadataValue::Float64(read_f64(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown GGUF metadata value type: {other}"),
        )),
    }
}
