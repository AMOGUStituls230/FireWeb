use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};

use crate::f16::f16_to_f32;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            14 => Ok(Self::Q6_K),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported GGML quant type: {v}"),
            )),
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q6_K => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q6_K => 210,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64, // relative to tensor data section start
}

impl GgufTensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_size(&self) -> u64 {
        let n = self.n_elements() as usize;
        let blk_elems = self.ggml_type.block_elements();
        let n_blocks = n.div_ceil(blk_elems);
        (n_blocks * self.ggml_type.block_bytes()) as u64
    }
}

#[derive(Debug, Clone)]
pub struct GgufFileHeader {
    pub version: u32,
    pub n_tensors: u64,
    pub n_kv: u64,
    pub alignment: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_offset: u64,
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF string exceeds 64MB safety cap",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_value<R: Read>(r: &mut R, vtype: u32) -> io::Result<GgufValue> {
    match vtype {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            let mut arr = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                arr.push(read_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown GGUF value type: {vtype}"),
        )),
    }
}

/// Parses GGUF v2/v3 header, metadata, and tensor directory without loading tensor weights.
pub fn parse_gguf_header<R: Read + Seek>(r: &mut R) -> io::Result<GgufFileHeader> {
    r.seek(SeekFrom::Start(0))?;
    let magic = read_u32(r)?;
    if magic != GGUF_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid GGUF magic: 0x{magic:08X}"),
        ));
    }
    let version = read_u32(r)?;
    if version < 2 || version > 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF version: {version}"),
        ));
    }
    let n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;

    let mut metadata = HashMap::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = read_string(r)?;
        let vtype = read_u32(r)?;
        let val = read_value(r, vtype)?;
        metadata.insert(key, val);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT)
        .max(1);

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_string(r)?;
        let n_dims = read_u32(r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(r)?);
        }
        let ggml_type = GgmlType::from_u32(read_u32(r)?)?;
        let offset = read_u64(r)?;
        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let pos = r.stream_position()?;
    let data_offset = pos.div_ceil(alignment) * alignment;

    Ok(GgufFileHeader {
        version,
        n_tensors,
        n_kv,
        alignment,
        metadata,
        tensors,
        data_offset,
    })
}

/// Reference GGUF Q4_K dequantizer (144 bytes -> 256 f32 weights).
pub fn dequantize_gguf_q4_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), 144);
    debug_assert_eq!(out.len(), 256);

    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        mn[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }

    let mut y_idx = 0;
    let mut q_idx = 0;
    let mut is = 0;
    for _chunk in 0..4 {
        let d1 = d * (sc[is] as f32);
        let m1 = dmin * (mn[is] as f32);
        let d2 = d * (sc[is + 1] as f32);
        let m2 = dmin * (mn[is + 1] as f32);

        for l in 0..32 {
            out[y_idx + l] = d1 * ((qs[q_idx + l] & 0x0F) as f32) - m1;
        }
        for l in 0..32 {
            out[y_idx + 32 + l] = d2 * ((qs[q_idx + l] >> 4) as f32) - m2;
        }
        y_idx += 64;
        q_idx += 32;
        is += 2;
    }
}

/// Reference GGUF Q6_K dequantizer (210 bytes -> 256 f32 weights).
pub fn dequantize_gguf_q6_k_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), 210);
    debug_assert_eq!(out.len(), 256);

    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    for half in 0..2 {
        let ql_h = &ql[half * 64..];
        let qh_h = &qh[half * 32..];
        let sc_h = &scales[half * 8..];
        let out_h = &mut out[half * 128..];

        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
            let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
            let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;

            out_h[l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
            out_h[l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
            out_h[l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
            out_h[l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Reference GGUF Q8_0 dequantizer (34 bytes -> 32 f32 weights).
pub fn dequantize_gguf_q8_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), 34);
    debug_assert_eq!(out.len(), 32);

    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for i in 0..32 {
        out[i] = d * (block[2 + i] as i8 as f32);
    }
}
