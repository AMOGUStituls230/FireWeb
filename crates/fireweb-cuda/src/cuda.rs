//! Zero-dependency CUDA Driver API (`nvcuda.dll`) wrapper for Windows.
//!
//! Dynamically loads `nvcuda.dll` via `kernel32.dll` (`LoadLibraryA` / `GetProcAddress`),
//! requiring no `nvcc`, no CUDA Toolkit, and no MSVC C++ compiler.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DEFAULT: c_uint = 0;
const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
const CU_CTX_MAP_HOST: c_uint = 0x08;
const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
}

macro_rules! load_fn {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let cname = concat!($name, "\0");
        let sym = unsafe { GetProcAddress($lib, cname.as_ptr() as *const c_char) };
        if sym.is_null() {
            return Err(format!("Failed to load CUDA symbol: {}", $name));
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(sym) }
    }};
}

#[allow(non_snake_case, dead_code)]
pub struct CudaApi {
    cuInit: unsafe extern "system" fn(c_uint) -> CUresult,
    cuDeviceGet: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceTotalMem_v2: unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuCtxCreate_v2: unsafe extern "system" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    cuCtxDestroy_v2: unsafe extern "system" fn(CUcontext) -> CUresult,
    cuCtxSynchronize: unsafe extern "system" fn() -> CUresult,
    cuModuleLoadDataEx: unsafe extern "system" fn(
        *mut CUmodule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CUresult,
    cuModuleUnload: unsafe extern "system" fn(CUmodule) -> CUresult,
    cuModuleGetFunction:
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuFuncGetAttribute:
        unsafe extern "system" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    cuFuncSetAttribute:
        unsafe extern "system" fn(CUfunction, c_int, c_int) -> CUresult,
    cuMemAlloc_v2: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    cuMemGetInfo_v2: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
    cuMemAllocHost_v2: unsafe extern "system" fn(*mut *mut c_void, usize) -> CUresult,
    cuMemHostAlloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    cuMemHostGetDevicePointer_v2:
        unsafe extern "system" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    cuMemFreeHost: unsafe extern "system" fn(*mut c_void) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemcpyHtoDAsync_v2:
        unsafe extern "system" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cuMemcpyDtoHAsync_v2:
        unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    cuMemsetD32_v2: unsafe extern "system" fn(CUdeviceptr, c_uint, usize) -> CUresult,
    cuMemsetD32Async: unsafe extern "system" fn(CUdeviceptr, c_uint, usize, CUstream) -> CUresult,
    cuStreamCreate: unsafe extern "system" fn(*mut CUstream, c_uint) -> CUresult,
    cuStreamDestroy_v2: unsafe extern "system" fn(CUstream) -> CUresult,
    cuStreamSynchronize: unsafe extern "system" fn(CUstream) -> CUresult,
    cuEventCreate: unsafe extern "system" fn(*mut CUevent, c_uint) -> CUresult,
    cuEventDestroy_v2: unsafe extern "system" fn(CUevent) -> CUresult,
    cuEventRecord: unsafe extern "system" fn(CUevent, CUstream) -> CUresult,
    cuEventSynchronize: unsafe extern "system" fn(CUevent) -> CUresult,
    cuEventElapsedTime: unsafe extern "system" fn(*mut f32, CUevent, CUevent) -> CUresult,
    cuLaunchKernel: unsafe extern "system" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cuStreamBeginCapture_v2: unsafe extern "system" fn(CUstream, c_int) -> CUresult,
    cuStreamEndCapture: unsafe extern "system" fn(CUstream, *mut CUgraph) -> CUresult,
    cuGraphInstantiateWithFlags:
        unsafe extern "system" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    cuGraphLaunch: unsafe extern "system" fn(CUgraphExec, CUstream) -> CUresult,
    cuGraphExecDestroy: unsafe extern "system" fn(CUgraphExec) -> CUresult,
    cuGraphDestroy: unsafe extern "system" fn(CUgraph) -> CUresult,
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let dll = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr() as *const c_char) };
        if dll.is_null() {
            return Err("Failed to load nvcuda.dll (is an NVIDIA driver installed?)".into());
        }
        Ok(Self {
            cuInit: load_fn!(dll, "cuInit", _),
            cuDeviceGet: load_fn!(dll, "cuDeviceGet", _),
            cuDeviceGetName: load_fn!(dll, "cuDeviceGetName", _),
            cuDeviceTotalMem_v2: load_fn!(dll, "cuDeviceTotalMem_v2", _),
            cuDeviceGetAttribute: load_fn!(dll, "cuDeviceGetAttribute", _),
            cuCtxCreate_v2: load_fn!(dll, "cuCtxCreate_v2", _),
            cuCtxDestroy_v2: load_fn!(dll, "cuCtxDestroy_v2", _),
            cuCtxSynchronize: load_fn!(dll, "cuCtxSynchronize", _),
            cuModuleLoadDataEx: load_fn!(dll, "cuModuleLoadDataEx", _),
            cuModuleUnload: load_fn!(dll, "cuModuleUnload", _),
            cuModuleGetFunction: load_fn!(dll, "cuModuleGetFunction", _),
            cuFuncGetAttribute: load_fn!(dll, "cuFuncGetAttribute", _),
            cuFuncSetAttribute: load_fn!(dll, "cuFuncSetAttribute", _),
            cuMemAlloc_v2: load_fn!(dll, "cuMemAlloc_v2", _),
            cuMemFree_v2: load_fn!(dll, "cuMemFree_v2", _),
            cuMemGetInfo_v2: load_fn!(dll, "cuMemGetInfo_v2", _),
            cuMemAllocHost_v2: load_fn!(dll, "cuMemAllocHost_v2", _),
            cuMemHostAlloc: load_fn!(dll, "cuMemHostAlloc", _),
            cuMemHostGetDevicePointer_v2: load_fn!(dll, "cuMemHostGetDevicePointer_v2", _),
            cuMemFreeHost: load_fn!(dll, "cuMemFreeHost", _),
            cuMemcpyHtoD_v2: load_fn!(dll, "cuMemcpyHtoD_v2", _),
            cuMemcpyDtoH_v2: load_fn!(dll, "cuMemcpyDtoH_v2", _),
            cuMemcpyHtoDAsync_v2: load_fn!(dll, "cuMemcpyHtoDAsync_v2", _),
            cuMemcpyDtoHAsync_v2: load_fn!(dll, "cuMemcpyDtoHAsync_v2", _),
            cuMemsetD32_v2: load_fn!(dll, "cuMemsetD32_v2", _),
            cuMemsetD32Async: load_fn!(dll, "cuMemsetD32Async", _),
            cuStreamCreate: load_fn!(dll, "cuStreamCreate", _),
            cuStreamDestroy_v2: load_fn!(dll, "cuStreamDestroy_v2", _),
            cuStreamSynchronize: load_fn!(dll, "cuStreamSynchronize", _),
            cuEventCreate: load_fn!(dll, "cuEventCreate", _),
            cuEventDestroy_v2: load_fn!(dll, "cuEventDestroy_v2", _),
            cuEventRecord: load_fn!(dll, "cuEventRecord", _),
            cuEventSynchronize: load_fn!(dll, "cuEventSynchronize", _),
            cuEventElapsedTime: load_fn!(dll, "cuEventElapsedTime", _),
            cuLaunchKernel: load_fn!(dll, "cuLaunchKernel", _),
            cuStreamBeginCapture_v2: load_fn!(dll, "cuStreamBeginCapture_v2", _),
            cuStreamEndCapture: load_fn!(dll, "cuStreamEndCapture", _),
            cuGraphInstantiateWithFlags: load_fn!(dll, "cuGraphInstantiateWithFlags", _),
            cuGraphLaunch: load_fn!(dll, "cuGraphLaunch", _),
            cuGraphExecDestroy: load_fn!(dll, "cuGraphExecDestroy", _),
            cuGraphDestroy: load_fn!(dll, "cuGraphDestroy", _),
        })
    }
}

#[inline]
fn check(res: CUresult, op: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {res} in {op}"))
    }
}

pub struct DeviceInfo {
    pub name: String,
    pub total_vram_bytes: usize,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub mem_clock_khz: i32,
    pub mem_bus_width_bits: i32,
}

impl DeviceInfo {
    pub fn theoretical_bandwidth_gb_s(&self) -> f64 {
        // GDDR6 effective data rate = 2 * mem_clock_khz * 1e3 * (bus_width / 8)
        2.0 * (self.mem_clock_khz as f64) * 1000.0 * (self.mem_bus_width_bits as f64 / 8.0) / 1e9
    }
}

pub struct CudaContext {
    pub api: CudaApi,
    ctx: CUcontext,
    pub info: DeviceInfo,
}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        let api = CudaApi::load()?;
        check(unsafe { (api.cuInit)(0) }, "cuInit")?;

        let mut dev: CUdevice = 0;
        check(
            unsafe { (api.cuDeviceGet)(&mut dev, device_ordinal) },
            "cuDeviceGet",
        )?;

        let mut name_buf = [0i8; 256];
        check(
            unsafe { (api.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, dev) },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut total_vram_bytes: usize = 0;
        check(
            unsafe { (api.cuDeviceTotalMem_v2)(&mut total_vram_bytes, dev) },
            "cuDeviceTotalMem_v2",
        )?;

        let attr = |id: c_int| -> i32 {
            let mut val: c_int = 0;
            unsafe { (api.cuDeviceGetAttribute)(&mut val, id, dev) };
            val
        };

        let info = DeviceInfo {
            name,
            total_vram_bytes,
            sm_count: attr(16),           // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            cc_major: attr(75),           // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            cc_minor: attr(76),           // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
            mem_clock_khz: attr(36),      // CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE
            mem_bus_width_bits: attr(37), // CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH
        };

        let mut ctx: CUcontext = ptr::null_mut();
        check(
            unsafe { (api.cuCtxCreate_v2)(&mut ctx, CU_CTX_MAP_HOST, dev) },
            "cuCtxCreate_v2",
        )?;

        Ok(Self { api, ctx, info })
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        check(
            unsafe { (self.api.cuMemGetInfo_v2)(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_bytes, total_bytes))
    }

    #[allow(dead_code)]
    pub fn sync(&self) -> Result<(), String> {
        check(unsafe { (self.api.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    pub fn load_ptx(&self, ptx_src: &str) -> Result<CudaModule<'_>, String> {
        let c_ptx = CString::new(ptx_src).map_err(|e| e.to_string())?;
        let mut info_log = vec![0u8; 4096];
        let mut err_log = vec![0u8; 8192];

        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut option_vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr() as *mut c_void,
            info_log.len() as *mut c_void,
            err_log.as_mut_ptr() as *mut c_void,
            err_log.len() as *mut c_void,
        ];

        let mut module: CUmodule = ptr::null_mut();
        let res = unsafe {
            (self.api.cuModuleLoadDataEx)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                options.len() as c_uint,
                options.as_mut_ptr(),
                option_vals.as_mut_ptr(),
            )
        };
        if res != 0 {
            let err_str = CStr::from_bytes_until_nul(&err_log)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| String::from_utf8_lossy(&err_log).into_owned());
            return Err(format!("PTX JIT failed (code {res}): {err_str}"));
        }
        Ok(CudaModule {
            api: &self.api,
            module,
        })
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<DeviceBuf<'_>, String> {
        let mut ptr: CUdeviceptr = 0;
        let alloc_size = bytes.max(4);
        check(
            unsafe { (self.api.cuMemAlloc_v2)(&mut ptr, alloc_size) },
            "cuMemAlloc_v2",
        )?;
        Ok(DeviceBuf {
            api: &self.api,
            ptr,
            bytes: alloc_size,
            owned: true,
        })
    }

    pub fn alloc_f32(&self, len: usize) -> Result<DeviceBuf<'_>, String> {
        self.alloc_bytes(len * std::mem::size_of::<f32>())
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<DeviceBuf<'_>, String> {
        let buf = self.alloc_bytes(data.len())?;
        if !data.is_empty() {
            check(
                unsafe {
                    (self.api.cuMemcpyHtoD_v2)(buf.ptr, data.as_ptr() as *const c_void, data.len())
                },
                "cuMemcpyHtoD_v2",
            )?;
            check(
                unsafe { (self.api.cuStreamSynchronize)(ptr::null_mut()) },
                "cuStreamSynchronize(0)",
            )?;
        }
        Ok(buf)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<DeviceBuf<'_>, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const u8,
                std::mem::size_of_val(data),
            )
        };
        self.upload_bytes(bytes)
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf<'_>, String> {
        let mut ptr: *mut c_void = ptr::null_mut();
        check(
            unsafe { (self.api.cuMemAllocHost_v2)(&mut ptr, bytes.max(4)) },
            "cuMemAllocHost_v2",
        )?;
        Ok(PinnedBuf {
            api: &self.api,
            ptr: ptr as *mut u8,
            len: bytes,
        })
    }

    pub fn alloc_pinned_dev(&self, bytes: usize) -> Result<PinnedDevBuf<'_>, String> {
        let mut ptr: *mut c_void = ptr::null_mut();
        check(
            unsafe { (self.api.cuMemHostAlloc)(&mut ptr, bytes.max(4), CU_MEMHOSTALLOC_DEVICEMAP) },
            "cuMemHostAlloc",
        )?;
        let mut dptr: CUdeviceptr = 0;
        if let Err(e) = check(
            unsafe { (self.api.cuMemHostGetDevicePointer_v2)(&mut dptr, ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            unsafe {
                (self.api.cuMemFreeHost)(ptr);
            }
            return Err(e);
        }
        Ok(PinnedDevBuf {
            api: &self.api,
            host_ptr: ptr as *mut u8,
            dev_ptr: dptr,
            len: bytes,
        })
    }

    /// Non-owning `DeviceBuf` view over a UVA device pointer (e.g. the
    /// `dev_ptr` of a `PinnedDevBuf` host-mapped allocation). Kernels can read
    /// through it like any device pointer; nothing is freed on drop.
    ///
    /// # Safety contract
    /// The caller must guarantee the underlying host allocation outlives every
    /// use of the returned buffer (in `Runner`, `embd_host_dev` is declared
    /// after `embd_dev`, so the view drops first).
    #[allow(dead_code)]
    pub fn device_view_uva(&self, dev_ptr: u64, bytes: usize) -> DeviceBuf<'_> {
        DeviceBuf {
            api: &self.api,
            ptr: dev_ptr,
            bytes: bytes.max(4),
            owned: false,
        }
    }

    pub fn create_stream(&self) -> Result<CudaStream<'_>, String> {
        let mut stream: CUstream = ptr::null_mut();
        check(
            unsafe { (self.api.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(CudaStream {
            api: &self.api,
            stream,
        })
    }

    pub fn create_event(&self) -> Result<CudaEvent<'_>, String> {
        let mut event: CUevent = ptr::null_mut();
        check(
            unsafe { (self.api.cuEventCreate)(&mut event, CU_EVENT_DEFAULT) },
            "cuEventCreate",
        )?;
        Ok(CudaEvent {
            api: &self.api,
            event,
        })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuCtxDestroy_v2)(self.ctx);
        }
    }
}

/// Bump allocator over a small number of large device allocations.
///
/// Model scratch buffers share the process lifetime and are never freed
/// individually, so allocating one contiguous chunk per ~32 MiB removes most
/// `cuMemAlloc_v2` calls without changing any kernel-visible pointer.
/// Returned `DeviceBuf`s are non-owning views; the arena owns the chunks.
pub struct DeviceArena<'a> {
    ctx: &'a CudaContext,
    chunks: Vec<DeviceBuf<'a>>,
    offset: usize,
    chunk_size: usize,
    used_bytes: usize,
}

impl<'a> DeviceArena<'a> {
    pub fn new(ctx: &'a CudaContext, chunk_size: usize) -> Self {
        Self {
            ctx,
            chunks: Vec::new(),
            offset: 0,
            chunk_size: chunk_size.max(4096),
            used_bytes: 0,
        }
    }

    pub fn alloc_bytes(&mut self, bytes: usize) -> Result<DeviceBuf<'a>, String> {
        let alloc_size = bytes.max(4);
        let aligned = (alloc_size + 255) & !255;
        let need_new_chunk = self
            .chunks
            .last()
            .map_or(true, |chunk| self.offset + aligned > chunk.bytes);
        if need_new_chunk {
            let capacity = aligned.max(self.chunk_size);
            self.chunks.push(self.ctx.alloc_bytes(capacity)?);
            self.offset = 0;
        }
        let chunk = self
            .chunks
            .last()
            .ok_or_else(|| "device arena has no chunks".to_string())?;
        let offset = self.offset;
        self.offset += aligned;
        self.used_bytes += aligned;
        Ok(chunk.view(offset, alloc_size))
    }

    pub fn alloc_f32(&mut self, len: usize) -> Result<DeviceBuf<'a>, String> {
        self.alloc_bytes(len * std::mem::size_of::<f32>())
    }

    /// `(chunk_count, capacity_bytes, aligned_used_bytes)` for diagnostics.
    #[allow(dead_code)]
    pub fn stats(&self) -> (usize, usize, usize) {
        let capacity = self.chunks.iter().map(|chunk| chunk.bytes).sum();
        (self.chunks.len(), capacity, self.used_bytes)
    }
}

pub struct CudaModule<'a> {
    api: &'a CudaApi,
    module: CUmodule,
}

impl<'a> CudaModule<'a> {
    pub fn get_fn(&self, name: &str) -> Result<CudaFunction<'a>, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: CUfunction = ptr::null_mut();
        check(
            unsafe { (self.api.cuModuleGetFunction)(&mut func, self.module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(CudaFunction {
            api: self.api,
            func,
        })
    }
}

impl Drop for CudaModule<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuModuleUnload)(self.module);
        }
    }
}

#[derive(Clone, Copy)]
pub struct CudaFunction<'a> {
    api: &'a CudaApi,
    func: CUfunction,
}

impl<'a> CudaFunction<'a> {
    /// Launch kernel with explicit grid/block dimensions and raw parameter pointers.
    ///
    /// # Safety
    /// Caller must ensure `params` match the PTX `.entry` signature and device pointers remain valid.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        check(
            unsafe {
                (self.api.cuLaunchKernel)(
                    self.func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    pub fn attr(&self, id: i32) -> Result<i32, String> {
        let mut val: c_int = 0;
        check(
            unsafe { (self.api.cuFuncGetAttribute)(&mut val, id, self.func) },
            "cuFuncGetAttribute",
        )?;
        Ok(val)
    }

    /// Registers per thread allocated by ptxas (`CU_FUNC_ATTRIBUTE_NUM_REGS = 4`).
    pub fn num_regs(&self) -> Result<i32, String> {
        self.attr(4)
    }

    /// Static shared memory bytes per block (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1`).
    pub fn shared_bytes(&self) -> Result<i32, String> {
        self.attr(1)
    }

    /// Max threads per block allowed by register pressure (`CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0`).
    pub fn max_threads_per_block(&self) -> Result<i32, String> {
        self.attr(0)
    }

    pub fn set_attr(&self, id: i32, val: i32) -> Result<(), String> {
        check(
            unsafe { (self.api.cuFuncSetAttribute)(self.func, id, val) },
            "cuFuncSetAttribute",
        )
    }

    /// Hint SMEM vs L1 cache carveout percent (`CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9`, 0..100).
    pub fn set_preferred_smem_carveout(&self, pct: i32) {
        let _ = self.set_attr(9, pct);
    }
}

pub struct DeviceBuf<'a> {
    api: &'a CudaApi,
    pub ptr: CUdeviceptr,
    pub bytes: usize,
    owned: bool,
}

impl<'a> DeviceBuf<'a> {
    /// Non-owning view into this allocation at a byte offset. The parent
    /// DeviceBuf must outlive the view (same 'a lifetime guarantees this).
    pub fn view(&self, byte_offset: usize, byte_len: usize) -> DeviceBuf<'a> {
        DeviceBuf {
            api: self.api,
            ptr: self.ptr + byte_offset as u64,
            bytes: byte_len,
            owned: false,
        }
    }

    pub fn zero(&self) -> Result<(), String> {
        check(
            unsafe { (self.api.cuMemsetD32_v2)(self.ptr, 0, self.bytes / 4) },
            "cuMemsetD32_v2",
        )?;
        check(
            unsafe { (self.api.cuStreamSynchronize)(ptr::null_mut()) },
            "cuStreamSynchronize(0)",
        )
    }

    /// Stream-ordered memset (capturable into CUDA graphs).
    pub fn zero_async(&self, stream: &CudaStream<'_>) -> Result<(), String> {
        check(
            unsafe {
                (self.api.cuMemsetD32Async)(self.ptr, 0, self.bytes / 4, stream.stream)
            },
            "cuMemsetD32Async",
        )
    }

    pub fn download_f32(&self, len: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        check(
            unsafe {
                (self.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    len * std::mem::size_of::<f32>(),
                )
            },
            "cuMemcpyDtoH_v2",
        )?;
        Ok(out)
    }

    pub fn download_u32(&self, len: usize) -> Result<Vec<u32>, String> {
        let mut out = vec![0u32; len];
        check(
            unsafe {
                (self.api.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    len * std::mem::size_of::<u32>(),
                )
            },
            "cuMemcpyDtoH_v2",
        )?;
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn upload_f32_into(&self, data: &[f32]) -> Result<(), String> {
        check(
            unsafe {
                (self.api.cuMemcpyHtoD_v2)(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    std::mem::size_of_val(data),
                )
            },
            "cuMemcpyHtoD_v2",
        )?;
        check(
            unsafe { (self.api.cuStreamSynchronize)(ptr::null_mut()) },
            "cuStreamSynchronize(0)",
        )
    }

    pub fn upload_async(&self, pinned: &PinnedBuf<'_>, bytes: usize, stream: &CudaStream<'_>) -> Result<(), String> {
        check(
            unsafe {
                (self.api.cuMemcpyHtoDAsync_v2)(
                    self.ptr,
                    pinned.ptr as *const c_void,
                    bytes,
                    stream.stream,
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    /// Async device-to-host copy into pinned memory (capturable into graphs).
    pub fn download_async_into_pinned(
        &self,
        pinned: &PinnedBuf<'_>,
        bytes: usize,
        stream: &CudaStream<'_>,
    ) -> Result<(), String> {
        check(
            unsafe {
                (self.api.cuMemcpyDtoHAsync_v2)(
                    pinned.ptr as *mut c_void,
                    self.ptr,
                    bytes,
                    stream.stream,
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }
}

impl Drop for DeviceBuf<'_> {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                (self.api.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

pub struct PinnedBuf<'a> {
    api: &'a CudaApi,
    pub ptr: *mut u8,
    pub len: usize,
}

impl PinnedBuf<'_> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Write a u64 into the pinned buffer (single-producer use).
    pub fn store_u64(&self, v: u64) {
        unsafe { std::ptr::write_unaligned(self.ptr as *mut u64, v) }
    }

    /// Read a u64 from the pinned buffer.
    pub fn load_u64(&self) -> u64 {
        unsafe { std::ptr::read_unaligned(self.ptr as *const u64) }
    }

    /// Write a u32 at element index (single-producer use).
    pub fn store_u32(&self, idx: usize, v: u32) {
        unsafe { std::ptr::write_unaligned(self.ptr.add(idx * 4) as *mut u32, v) }
    }
}

impl Drop for PinnedBuf<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuMemFreeHost)(self.ptr as *mut c_void);
        }
    }
}

pub struct PinnedDevBuf<'a> {
    api: &'a CudaApi,
    host_ptr: *mut u8,
    pub dev_ptr: u64,
    pub len: usize,
}

impl PinnedDevBuf<'_> {
    #[allow(dead_code)]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
    }
}

impl Drop for PinnedDevBuf<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuMemFreeHost)(self.host_ptr as *mut c_void);
        }
    }
}

pub struct CudaStream<'a> {
    api: &'a CudaApi,
    pub stream: CUstream,
}

impl<'a> CudaStream<'a> {
    #[allow(dead_code)]
    pub fn sync(&self) -> Result<(), String> {
        check(
            unsafe { (self.api.cuStreamSynchronize)(self.stream) },
            "cuStreamSynchronize",
        )
    }

    pub fn record(&self, ev: &CudaEvent<'_>) -> Result<(), String> {
        check(
            unsafe { (self.api.cuEventRecord)(ev.event, self.stream) },
            "cuEventRecord",
        )
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        check(
            unsafe { (self.api.cuStreamBeginCapture_v2)(self.stream, CU_STREAM_CAPTURE_MODE_GLOBAL) },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn end_capture(&self) -> Result<CudaGraphExec<'a>, String> {
        let mut graph: CUgraph = ptr::null_mut();
        check(
            unsafe { (self.api.cuStreamEndCapture)(self.stream, &mut graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let res = unsafe { (self.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        unsafe { (self.api.cuGraphDestroy)(graph) };
        check(res, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec {
            cu_graph_launch: self.api.cuGraphLaunch,
            cu_graph_exec_destroy: self.api.cuGraphExecDestroy,
            exec,
            _marker: std::marker::PhantomData,
        })
    }
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuStreamDestroy_v2)(self.stream);
        }
    }
}

/// Instantiated CUDA graph. The `'a` parameter is phantom — the two driver
/// entry points the exec needs are copied out of `CudaApi` at instantiation,
/// so an exec is NOT tied to a `CudaApi` borrow and can be stored in
/// long-lived caches (e.g. `Runner`). It keeps the stream's api lifetime for
/// covariance/source compatibility. CUDA graphs are stream-agnostic after
/// instantiation — `cuGraphLaunch` accepts whichever stream the caller uses.
pub struct CudaGraphExec<'a> {
    cu_graph_launch: unsafe extern "system" fn(CUgraphExec, CUstream) -> CUresult,
    cu_graph_exec_destroy: unsafe extern "system" fn(CUgraphExec) -> CUresult,
    exec: CUgraphExec,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl CudaGraphExec<'_> {
    pub fn launch(&self, stream: &CudaStream<'_>) -> Result<(), String> {
        check(
            unsafe { (self.cu_graph_launch)(self.exec, stream.stream) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.cu_graph_exec_destroy)(self.exec);
        }
    }
}

pub struct CudaEvent<'a> {
    api: &'a CudaApi,
    event: CUevent,
}

impl CudaEvent<'_> {
    #[allow(dead_code)]
    pub fn sync(&self) -> Result<(), String> {
        check(
            unsafe { (self.api.cuEventSynchronize)(self.event) },
            "cuEventSynchronize",
        )
    }

    pub fn elapsed_ms(start: &CudaEvent<'_>, end: &CudaEvent<'_>) -> Result<f32, String> {
        let mut ms = 0.0f32;
        check(
            unsafe { (start.api.cuEventElapsedTime)(&mut ms, start.event, end.event) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.cuEventDestroy_v2)(self.event);
        }
    }
}
