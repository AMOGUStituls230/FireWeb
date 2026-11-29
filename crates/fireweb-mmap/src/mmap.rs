//! Zero-copy memory-mapped `.fwb` reader.
//!
//! Uses native OS virtual memory (`CreateFileMappingW`/`MapViewOfFile` on Windows,
//! `mmap` on Unix) so `.fwb` tensors and 4 KiB-aligned MoE experts are accessed directly
//! from the OS page cache without heap allocation or memcpy.

use std::fs::File;
use std::io;
use std::path::Path;
use std::slice;

use crate::format::{
    compute_header_crc32, crc32, FwbExpertEntry, FwbHeader, FwbTensorDesc, FWB_FLAG_CRC32,
    FWB_MAGIC, FWB_PAGE_SIZE, FWB_VERSION,
};

pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
    _file: File,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap empty file",
            ));
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            type Handle = *mut core::ffi::c_void;
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x04;

            extern "system" {
                fn CreateFileMappingW(
                    hFile: Handle,
                    lpFileMappingAttributes: *const core::ffi::c_void,
                    flProtect: u32,
                    dwMaximumSizeHigh: u32,
                    dwMaximumSizeLow: u32,
                    lpName: *const u16,
                ) -> Handle;
                fn MapViewOfFile(
                    hFileMappingObject: Handle,
                    dwDesiredAccess: u32,
                    dwFileOffsetHigh: u32,
                    dwFileOffsetLow: u32,
                    dwNumberOfBytesToMap: usize,
                ) -> *const core::ffi::c_void;
                fn CloseHandle(hObject: Handle) -> i32;
            }

            let raw_handle = file.as_raw_handle();
            let mapping = unsafe {
                CreateFileMappingW(raw_handle, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = io::Error::last_os_error();
                unsafe {
                    CloseHandle(mapping);
                }
                return Err(err);
            }

            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: mapping,
                _file: file,
            })
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;

            extern "C" {
                fn mmap(
                    addr: *mut core::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut core::ffi::c_void;
            }

            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
                _file: file,
            })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            type Handle = *mut core::ffi::c_void;
            extern "system" {
                fn UnmapViewOfFile(lpBaseAddress: *const core::ffi::c_void) -> i32;
                fn CloseHandle(hObject: Handle) -> i32;
            }
            unsafe {
                UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
                CloseHandle(self.mapping_handle);
            }
        }
        #[cfg(unix)]
        {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

/// Zero-copy view over a memory-mapped `.fwb` model file.
pub struct FwbMappedModel {
    mmap: MmapRegion,
    header: FwbHeader,
}

impl FwbMappedModel {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mmap = MmapRegion::open(path)?;
        let bytes = mmap.as_slice();
        if bytes.len() < FWB_PAGE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file smaller than 4 KiB header page",
            ));
        }

        let header: FwbHeader = unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const FwbHeader) };
        if header.magic != FWB_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .fwb magic",
            ));
        }
        if header.version != FWB_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported .fwb version",
            ));
        }
        if (header.flags & FWB_FLAG_CRC32) != 0 {
            let expected = compute_header_crc32(&header);
            if expected != header.header_crc32 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "header CRC32 mismatch",
                ));
            }
        }

        let model = Self { mmap, header };
        model.validate_bounds()?;
        Ok(model)
    }

    fn validate_bounds(&self) -> io::Result<()> {
        let len = self.mmap.len() as u64;
        let expert_count = (self.header.n_layers as u64) * (self.header.n_experts as u64);
        let expert_bytes = expert_count * std::mem::size_of::<FwbExpertEntry>() as u64;
        if self.header.expert_index_offset + expert_bytes > len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "expert index out of bounds",
            ));
        }

        let tensor_bytes =
            (self.header.tensor_count as u64) * std::mem::size_of::<FwbTensorDesc>() as u64;
        if self.header.tensor_table_offset + tensor_bytes > len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "tensor table out of bounds",
            ));
        }

        for desc in self.tensors() {
            if desc.data_offset + desc.data_size > len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("tensor {} out of bounds", desc.name_str()),
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn header(&self) -> &FwbHeader {
        &self.header
    }

    #[inline]
    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn tensors(&self) -> &[FwbTensorDesc] {
        let count = self.header.tensor_count as usize;
        if count == 0 {
            return &[];
        }
        let ptr = unsafe {
            self.mmap
                .as_ptr()
                .add(self.header.tensor_table_offset as usize) as *const FwbTensorDesc
        };
        unsafe { slice::from_raw_parts(ptr, count) }
    }

    pub fn experts(&self) -> &[FwbExpertEntry] {
        let count = (self.header.n_layers as usize) * (self.header.n_experts as usize);
        if count == 0 {
            return &[];
        }
        let ptr = unsafe {
            self.mmap
                .as_ptr()
                .add(self.header.expert_index_offset as usize) as *const FwbExpertEntry
        };
        unsafe { slice::from_raw_parts(ptr, count) }
    }

    /// Zero-copy slice directly into the OS page cache for a tensor.
    #[inline]
    pub fn tensor_bytes(&self, desc: &FwbTensorDesc) -> &[u8] {
        let start = desc.data_offset as usize;
        let end = start + desc.data_size as usize;
        &self.mmap.as_slice()[start..end]
    }

    /// Zero-copy slice for a contiguous 4 KiB-aligned MoE expert (gate + up + down).
    pub fn expert_slice(&self, layer: u32, expert: u32) -> Option<&[u8]> {
        if layer >= self.header.n_layers || expert >= self.header.n_experts {
            return None;
        }
        let idx = (layer * self.header.n_experts + expert) as usize;
        let entry = &self.experts()[idx];
        let start = entry.file_offset as usize;
        let end = start + entry.byte_size as usize;
        Some(&self.mmap.as_slice()[start..end])
    }

    /// Zero-copy slice of the entire Hot VRAM section for single-DMA upload.
    pub fn hot_section_bytes(&self) -> &[u8] {
        let start = self.header.hot_data_offset as usize;
        let end = start + self.header.hot_data_size as usize;
        &self.mmap.as_slice()[start..end]
    }

    pub fn verify_all_checksums(&self) -> bool {
        if (self.header.flags & FWB_FLAG_CRC32) == 0 {
            return true;
        }
        for desc in self.tensors() {
            if crc32(self.tensor_bytes(desc)) != desc.crc32 {
                return false;
            }
        }
        true
    }
}
