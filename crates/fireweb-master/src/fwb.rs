//! FireWeb Binary Format (`.fwb` v1) definitions, serialization, and reader/inspector.
//!
//! Layout overview:
//!   [0..128)                 FwbHeader (128 bytes, 2x 64B cache lines)
//!   [metadata_offset..)      Metadata KV table (non-tokenizer GGUF metadata)
//!   [tokenizer_offset..)     Dedicated Tokenizer table (vocab, scores, types, merges, chat_template)
//!   [layer_index_offset..)   Layer & MoE execution plan table (64B per entry)
//!   [tensor_index_offset..)  Tensor descriptor table (96B per entry) + UTF-8 name pool
//!   [data_offset..)          Page-aligned (default 4096B) tensor payloads in execution order

use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};

use crate::gguf::{GgmlType, GgufMetadataValue};

pub const FWB_MAGIC: [u8; 4] = *b"FWB1";
pub const FWB_VERSION: u32 = 1;
pub const FWB_HEADER_SIZE: usize = 128;
pub const FWB_LAYER_ENTRY_SIZE: usize = 64;
pub const FWB_TENSOR_ENTRY_SIZE: usize = 96;

pub const FWB_FLAG_HAS_MOE: u32 = 1 << 0;
pub const FWB_FLAG_HAS_TOKENIZER: u32 = 1 << 1;
pub const FWB_FLAG_CRC32_ENABLED: u32 = 1 << 2;
pub const FWB_FLAG_HAS_SLAB: u32 = 1 << 3;

pub const TENSOR_FLAG_HOT_VRAM: u16 = 1 << 0;
pub const TENSOR_FLAG_MOE_ROUTED: u16 = 1 << 1;
pub const TENSOR_FLAG_MOE_SHARED: u16 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum TensorRole {
    Unknown = 0,
    TokenEmbedding = 1,
    OutputNorm = 2,
    LmHead = 3,
    AttnNorm = 4,
    AttnQkv = 5,
    AttnOutput = 6,
    FfnNorm = 7,
    FfnDense = 8,
    MoeRouter = 9,
    MoeSharedExpert = 10,
    MoeExpertGate = 11,
    MoeExpertUp = 12,
    MoeExpertDown = 13,
    MoeExpertPacked = 14,
}

impl TensorRole {
    pub fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::TokenEmbedding,
            2 => Self::OutputNorm,
            3 => Self::LmHead,
            4 => Self::AttnNorm,
            5 => Self::AttnQkv,
            6 => Self::AttnOutput,
            7 => Self::FfnNorm,
            8 => Self::FfnDense,
            9 => Self::MoeRouter,
            10 => Self::MoeSharedExpert,
            11 => Self::MoeExpertGate,
            12 => Self::MoeExpertUp,
            13 => Self::MoeExpertDown,
            14 => Self::MoeExpertPacked,
            _ => Self::Unknown,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::TokenEmbedding => "token_embd",
            Self::OutputNorm => "output_norm",
            Self::LmHead => "lm_head",
            Self::AttnNorm => "attn_norm",
            Self::AttnQkv => "attn_qkv",
            Self::AttnOutput => "attn_out",
            Self::FfnNorm => "ffn_norm",
            Self::FfnDense => "ffn_dense",
            Self::MoeRouter => "moe_router",
            Self::MoeSharedExpert => "moe_shared",
            Self::MoeExpertGate => "moe_exp_gate",
            Self::MoeExpertUp => "moe_exp_up",
            Self::MoeExpertDown => "moe_exp_down",
            Self::MoeExpertPacked => "moe_exp_packed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ArchId {
    Unknown = 0,
    Llama = 1,
    Qwen2 = 2,
    Mistral = 3,
    Mixtral = 4,
    DeepSeek2 = 5,
    Gemma2 = 6,
    Phi3 = 7,
    Qwen2Moe = 8,
}

impl ArchId {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "llama" => Self::Llama,
            "qwen2" => Self::Qwen2,
            "mistral" => Self::Mistral,
            "mixtral" => Self::Mixtral,
            "deepseek2" => Self::DeepSeek2,
            "gemma2" => Self::Gemma2,
            "phi3" => Self::Phi3,
            "qwen2moe" | "qwen3moe" => Self::Qwen2Moe,
            _ => Self::Unknown,
        }
    }

    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Llama,
            2 => Self::Qwen2,
            3 => Self::Mistral,
            4 => Self::Mixtral,
            5 => Self::DeepSeek2,
            6 => Self::Gemma2,
            7 => Self::Phi3,
            8 => Self::Qwen2Moe,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FwbHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub flags: u32,
    pub alignment: u32,
    pub arch_id: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_experts_used: u16,
    pub n_shared_experts: u16,
    pub vocab_size: u32,
    pub header_crc32: u32,
    pub tensor_count: u64,
    pub metadata_offset: u64,
    pub metadata_size: u64,
    pub tokenizer_offset: u64,
    pub tokenizer_size: u64,
    pub layer_index_offset: u64,
    pub layer_index_size: u64,
    pub tensor_index_offset: u64,
    pub tensor_index_size: u64,
    pub data_offset: u64,
    pub data_size: u64,
}

impl FwbHeader {
    pub fn to_bytes(&mut self) -> [u8; FWB_HEADER_SIZE] {
        let mut buf = [0u8; FWB_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.alignment.to_le_bytes());
        buf[16..20].copy_from_slice(&self.arch_id.to_le_bytes());
        buf[20..24].copy_from_slice(&self.n_layers.to_le_bytes());
        buf[24..28].copy_from_slice(&self.n_experts.to_le_bytes());
        buf[28..30].copy_from_slice(&self.n_experts_used.to_le_bytes());
        buf[30..32].copy_from_slice(&self.n_shared_experts.to_le_bytes());
        buf[32..36].copy_from_slice(&self.vocab_size.to_le_bytes());
        // 36..40 reserved for header_crc32
        buf[40..48].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[48..56].copy_from_slice(&self.metadata_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.metadata_size.to_le_bytes());
        buf[64..72].copy_from_slice(&self.tokenizer_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.tokenizer_size.to_le_bytes());
        buf[80..88].copy_from_slice(&self.layer_index_offset.to_le_bytes());
        buf[88..96].copy_from_slice(&self.layer_index_size.to_le_bytes());
        buf[96..104].copy_from_slice(&self.tensor_index_offset.to_le_bytes());
        buf[104..112].copy_from_slice(&self.tensor_index_size.to_le_bytes());
        buf[112..120].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[120..128].copy_from_slice(&self.data_size.to_le_bytes());

        // Compute CRC32 over the entire header with header_crc32 field zeroed.
        let crc = crc32(&buf);
        self.header_crc32 = crc;
        buf[36..40].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; FWB_HEADER_SIZE]) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        if magic != FWB_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid FWB magic: {:?}", magic),
            ));
        }
        let stored_crc = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        let mut zeroed = *buf;
        zeroed[36..40].fill(0);
        let actual_crc = crc32(&zeroed);
        if stored_crc != actual_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("FWB header CRC32 mismatch: stored={stored_crc:#x}, actual={actual_crc:#x}"),
            ));
        }

        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != FWB_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported FWB version: {version}"),
            ));
        }

        Ok(Self {
            magic,
            version,
            flags: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            alignment: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            arch_id: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            n_layers: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
            n_experts: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
            n_experts_used: u16::from_le_bytes(buf[28..30].try_into().unwrap()),
            n_shared_experts: u16::from_le_bytes(buf[30..32].try_into().unwrap()),
            vocab_size: u32::from_le_bytes(buf[32..36].try_into().unwrap()),
            header_crc32: stored_crc,
            tensor_count: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            metadata_offset: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            metadata_size: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
            tokenizer_offset: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            tokenizer_size: u64::from_le_bytes(buf[72..80].try_into().unwrap()),
            layer_index_offset: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
            layer_index_size: u64::from_le_bytes(buf[88..96].try_into().unwrap()),
            tensor_index_offset: u64::from_le_bytes(buf[96..104].try_into().unwrap()),
            tensor_index_size: u64::from_le_bytes(buf[104..112].try_into().unwrap()),
            data_offset: u64::from_le_bytes(buf[112..120].try_into().unwrap()),
            data_size: u64::from_le_bytes(buf[120..128].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone)]
pub struct FwbLayerEntry {
    pub layer_id: i32,
    pub first_tensor_idx: u32,
    pub tensor_count: u32,
    pub flags: u32,
    pub data_offset_start: u64,
    pub data_offset_end: u64,
    pub hot_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub moe_routed_bytes: u64,
    pub reserved: u64,
}

impl FwbLayerEntry {
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.layer_id.to_le_bytes())?;
        w.write_all(&self.first_tensor_idx.to_le_bytes())?;
        w.write_all(&self.tensor_count.to_le_bytes())?;
        w.write_all(&self.flags.to_le_bytes())?;
        w.write_all(&self.data_offset_start.to_le_bytes())?;
        w.write_all(&self.data_offset_end.to_le_bytes())?;
        w.write_all(&self.hot_bytes.to_le_bytes())?;
        w.write_all(&self.dense_ffn_bytes.to_le_bytes())?;
        w.write_all(&self.moe_routed_bytes.to_le_bytes())?;
        w.write_all(&self.reserved.to_le_bytes())?;
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b = [0u8; FWB_LAYER_ENTRY_SIZE];
        r.read_exact(&mut b)?;
        Ok(Self {
            layer_id: i32::from_le_bytes(b[0..4].try_into().unwrap()),
            first_tensor_idx: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            tensor_count: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            data_offset_start: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            data_offset_end: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            hot_bytes: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            dense_ffn_bytes: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            moe_routed_bytes: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            reserved: u64::from_le_bytes(b[56..64].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone)]
pub struct FwbTensorEntry {
    pub name: String,
    pub name_offset: u32,
    pub name_len: u32,
    pub ggml_type: GgmlType,
    pub n_dims: u32,
    pub dims: [u64; 4],
    pub layer_id: i32,
    pub expert_id: i32,
    pub role: TensorRole,
    pub flags: u16,
    pub crc32: u32,
    pub data_offset: u64,
    pub byte_size: u64,
    pub quant_block_elems: u32,
    pub quant_block_bytes: u32,
    pub reserved: u64,
}

impl FwbTensorEntry {
    pub fn write_record<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.name_offset.to_le_bytes())?;
        w.write_all(&self.name_len.to_le_bytes())?;
        w.write_all(&self.ggml_type.as_u32().to_le_bytes())?;
        w.write_all(&self.n_dims.to_le_bytes())?;
        for d in &self.dims {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&self.layer_id.to_le_bytes())?;
        w.write_all(&self.expert_id.to_le_bytes())?;
        w.write_all(&(self.role as u16).to_le_bytes())?;
        w.write_all(&self.flags.to_le_bytes())?;
        w.write_all(&self.crc32.to_le_bytes())?;
        w.write_all(&self.data_offset.to_le_bytes())?;
        w.write_all(&self.byte_size.to_le_bytes())?;
        w.write_all(&self.quant_block_elems.to_le_bytes())?;
        w.write_all(&self.quant_block_bytes.to_le_bytes())?;
        w.write_all(&self.reserved.to_le_bytes())?;
        Ok(())
    }

    pub fn read_record<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b = [0u8; FWB_TENSOR_ENTRY_SIZE];
        r.read_exact(&mut b)?;
        let dims = [
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
            u64::from_le_bytes(b[32..40].try_into().unwrap()),
            u64::from_le_bytes(b[40..48].try_into().unwrap()),
        ];
        Ok(Self {
            name: String::new(),
            name_offset: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            name_len: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            ggml_type: GgmlType::from_u32(u32::from_le_bytes(b[8..12].try_into().unwrap())),
            n_dims: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            dims,
            layer_id: i32::from_le_bytes(b[48..52].try_into().unwrap()),
            expert_id: i32::from_le_bytes(b[52..56].try_into().unwrap()),
            role: TensorRole::from_u16(u16::from_le_bytes(b[56..58].try_into().unwrap())),
            flags: u16::from_le_bytes(b[58..60].try_into().unwrap()),
            crc32: u32::from_le_bytes(b[60..64].try_into().unwrap()),
            data_offset: u64::from_le_bytes(b[64..72].try_into().unwrap()),
            byte_size: u64::from_le_bytes(b[72..80].try_into().unwrap()),
            quant_block_elems: u32::from_le_bytes(b[80..84].try_into().unwrap()),
            quant_block_bytes: u32::from_le_bytes(b[84..88].try_into().unwrap()),
            reserved: u64::from_le_bytes(b[88..96].try_into().unwrap()),
        })
    }
}

#[derive(Debug)]
pub struct FwbFile {
    pub header: FwbHeader,
    pub metadata: Vec<(String, GgufMetadataValue)>,
    pub tokenizer_metadata: Vec<(String, GgufMetadataValue)>,
    pub layers: Vec<FwbLayerEntry>,
    pub tensors: Vec<FwbTensorEntry>,
}

impl FwbFile {
    /// Reads an `.fwb` file's header, metadata, tokenizer, layer index, and tensor index.
    /// Does not load tensor payloads into memory.
    pub fn open<R: Read + Seek>(reader: &mut R) -> io::Result<Self> {
        let mut br = BufReader::with_capacity(256 * 1024, reader);
        br.seek(SeekFrom::Start(0))?;
        let mut hbuf = [0u8; FWB_HEADER_SIZE];
        br.read_exact(&mut hbuf)?;
        let header = FwbHeader::from_bytes(&hbuf)?;

        br.seek(SeekFrom::Start(header.metadata_offset))?;
        let metadata = read_kv_section(&mut br)?;

        let tokenizer_metadata = if header.tokenizer_size > 0 {
            br.seek(SeekFrom::Start(header.tokenizer_offset))?;
            read_kv_section(&mut br)?
        } else {
            Vec::new()
        };

        br.seek(SeekFrom::Start(header.layer_index_offset))?;
        let n_layer_entries = (header.layer_index_size as usize) / FWB_LAYER_ENTRY_SIZE;
        let mut layers = Vec::with_capacity(n_layer_entries);
        for _ in 0..n_layer_entries {
            layers.push(FwbLayerEntry::read_from(&mut br)?);
        }

        br.seek(SeekFrom::Start(header.tensor_index_offset))?;
        let mut tensors = Vec::with_capacity(header.tensor_count as usize);
        for _ in 0..header.tensor_count {
            tensors.push(FwbTensorEntry::read_record(&mut br)?);
        }
        let mut name_pool_len_buf = [0u8; 4];
        br.read_exact(&mut name_pool_len_buf)?;
        let name_pool_len = u32::from_le_bytes(name_pool_len_buf) as usize;
        let mut name_pool = vec![0u8; name_pool_len];
        br.read_exact(&mut name_pool)?;

        for t in &mut tensors {
            let start = t.name_offset as usize;
            let end = start + t.name_len as usize;
            if end > name_pool.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Tensor name out of bounds in FWB name pool",
                ));
            }
            t.name = String::from_utf8_lossy(&name_pool[start..end]).into_owned();
        }

        Ok(Self {
            header,
            metadata,
            tokenizer_metadata,
            layers,
            tensors,
        })
    }
}

pub fn write_kv_section<W: Write>(
    w: &mut W,
    entries: &[&(String, GgufMetadataValue)],
) -> io::Result<()> {
    w.write_all(&(entries.len() as u32).to_le_bytes())?;
    for (k, v) in entries {
        let kb = k.as_bytes();
        w.write_all(&(kb.len() as u32).to_le_bytes())?;
        w.write_all(kb)?;
        write_meta_value(w, v)?;
    }
    Ok(())
}

pub fn read_kv_section<R: Read>(r: &mut R) -> io::Result<Vec<(String, GgufMetadataValue)>> {
    let mut cbuf = [0u8; 4];
    r.read_exact(&mut cbuf)?;
    let count = u32::from_le_bytes(cbuf) as usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        r.read_exact(&mut cbuf)?;
        let klen = u32::from_le_bytes(cbuf) as usize;
        let mut kbuf = vec![0u8; klen];
        r.read_exact(&mut kbuf)?;
        let key = String::from_utf8(kbuf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let val = read_meta_value(r)?;
        out.push((key, val));
    }
    Ok(out)
}

fn write_meta_value<W: Write>(w: &mut W, v: &GgufMetadataValue) -> io::Result<()> {
    w.write_all(&v.type_id().to_le_bytes())?;
    write_meta_payload(w, v)
}

fn write_meta_payload<W: Write>(w: &mut W, v: &GgufMetadataValue) -> io::Result<()> {
    match v {
        GgufMetadataValue::Uint8(x) => w.write_all(&[*x]),
        GgufMetadataValue::Int8(x) => w.write_all(&[*x as u8]),
        GgufMetadataValue::Uint16(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Int16(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Uint32(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Int32(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Float32(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Bool(x) => w.write_all(&[u8::from(*x)]),
        GgufMetadataValue::String(s) => {
            let b = s.as_bytes();
            w.write_all(&(b.len() as u32).to_le_bytes())?;
            w.write_all(b)
        }
        GgufMetadataValue::Array(arr) => {
            let elem_type = arr.first().map(|e| e.type_id()).unwrap_or(0);
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(arr.len() as u32).to_le_bytes())?;
            for item in arr {
                write_meta_payload(w, item)?;
            }
            Ok(())
        }
        GgufMetadataValue::Uint64(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Int64(x) => w.write_all(&x.to_le_bytes()),
        GgufMetadataValue::Float64(x) => w.write_all(&x.to_le_bytes()),
    }
}

fn read_meta_value<R: Read>(r: &mut R) -> io::Result<GgufMetadataValue> {
    let mut tbuf = [0u8; 4];
    r.read_exact(&mut tbuf)?;
    let tid = u32::from_le_bytes(tbuf);
    read_meta_payload(r, tid)
}

fn read_meta_payload<R: Read>(r: &mut R, tid: u32) -> io::Result<GgufMetadataValue> {
    let mut b1 = [0u8; 1];
    let mut b2 = [0u8; 2];
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    match tid {
        0 => {
            r.read_exact(&mut b1)?;
            Ok(GgufMetadataValue::Uint8(b1[0]))
        }
        1 => {
            r.read_exact(&mut b1)?;
            Ok(GgufMetadataValue::Int8(b1[0] as i8))
        }
        2 => {
            r.read_exact(&mut b2)?;
            Ok(GgufMetadataValue::Uint16(u16::from_le_bytes(b2)))
        }
        3 => {
            r.read_exact(&mut b2)?;
            Ok(GgufMetadataValue::Int16(i16::from_le_bytes(b2)))
        }
        4 => {
            r.read_exact(&mut b4)?;
            Ok(GgufMetadataValue::Uint32(u32::from_le_bytes(b4)))
        }
        5 => {
            r.read_exact(&mut b4)?;
            Ok(GgufMetadataValue::Int32(i32::from_le_bytes(b4)))
        }
        6 => {
            r.read_exact(&mut b4)?;
            Ok(GgufMetadataValue::Float32(f32::from_le_bytes(b4)))
        }
        7 => {
            r.read_exact(&mut b1)?;
            Ok(GgufMetadataValue::Bool(b1[0] != 0))
        }
        8 => {
            r.read_exact(&mut b4)?;
            let len = u32::from_le_bytes(b4) as usize;
            let mut sbuf = vec![0u8; len];
            r.read_exact(&mut sbuf)?;
            let s = String::from_utf8(sbuf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Ok(GgufMetadataValue::String(s))
        }
        9 => {
            r.read_exact(&mut b4)?;
            let elem_type = u32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let count = u32::from_le_bytes(b4) as usize;
            let mut arr = Vec::with_capacity(count.min(65536));
            for _ in 0..count {
                arr.push(read_meta_payload(r, elem_type)?);
            }
            Ok(GgufMetadataValue::Array(arr))
        }
        10 => {
            r.read_exact(&mut b8)?;
            Ok(GgufMetadataValue::Uint64(u64::from_le_bytes(b8)))
        }
        11 => {
            r.read_exact(&mut b8)?;
            Ok(GgufMetadataValue::Int64(i64::from_le_bytes(b8)))
        }
        12 => {
            r.read_exact(&mut b8)?;
            Ok(GgufMetadataValue::Float64(f64::from_le_bytes(b8)))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown FWB metadata type id: {other}"),
        )),
    }
}

/// IEEE 802.3 CRC32 (zlib-compatible) via `crc32fast` (PCLMULQDQ-accelerated
/// on x86_64, slicing-by-16 fallback elsewhere). ~10-20 GiB/s per thread.
#[inline]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new_with_initial(crc);
    h.update(data);
    h.finalize()
}

#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_vectors_and_chaining() {
        // CRC32("123456789") = 0xCBF43926 (standard check value)
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_update(0, b"123456789"), 0xCBF4_3926);
        // Chained updates must equal a single-shot hash.
        let (a, b) = b"hello fireweb world".split_at(7);
        assert_eq!(crc32_update(crc32_update(0, a), b), crc32(b"hello fireweb world"));
        assert_eq!(crc32_update(0xDEAD_BEEF, b""), 0xDEAD_BEEF);
    }
}
