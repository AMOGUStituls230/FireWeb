//! FireWebMaster (`fireweb_master`): Streaming GGUF v3 -> FireWeb (`.fwb`) converter.
//!
//! Designed for constant-memory (~16-32 MiB RAM) streaming conversion of large
//! quantized GGUF models (including MoE models and 27B+ dense models) into a
//! page-aligned, zero-copy `mmap`- and DMA-ready `.fwb` binary format.

pub mod converter;
pub mod fwb;
pub mod gguf;

pub use converter::{ConvertOptions, ConvertStats, convert_gguf_to_fwb};
pub use fwb::{FwbFile, FwbHeader, FwbLayerEntry, FwbTensorEntry, TensorRole};
pub use gguf::{GgmlType, GgufFile, GgufMetadataValue, GgufTensorInfo};
