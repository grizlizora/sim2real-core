//! Zero-dep Lock-Free SPSC Shared Memory Ring (`mmap`, ~21.3 KiB L1d, 64B cache-line aligned).
#![allow(unsafe_code)]

use core::{cell::UnsafeCell, mem::size_of, sync::atomic::{AtomicU64, Ordering}};
use sim2real_core::{ControlStepInput, ControlStepOutput};
#[cfg(unix)]
use std::fs::OpenOptions;
use std::path::Path;

pub const SHM_MAGIC: u64 = 0x5332_525F_5348_4D31;
pub const SHM_VERSION: u32 = 1;
pub const SHM_CAP: usize = 64;
pub const SHM_MASK: usize = SHM_CAP - 1;

#[repr(C, align(64))]
#[derive(Debug)]
pub struct ShmHeader {
    pub magic: u64, pub version: u32, pub capacity: u32,
    pub input_bytes: u32, pub output_bytes: u32, _pad: [u8; 40],
}

#[repr(C, align(64))]
#[derive(Debug)]
pub struct CacheAlignedIndex { pub value: AtomicU64, _pad: [u8; 56] }

#[repr(C, align(64))]
#[derive(Debug)]
pub struct Sim2RealShmRing {
    pub hdr: ShmHeader,
    pub cmd_head: CacheAlignedIndex, pub cmd_tail: CacheAlignedIndex,
    pub out_head: CacheAlignedIndex, pub out_tail: CacheAlignedIndex,
    pub cmd_slots: [UnsafeCell<ControlStepInput>; SHM_CAP],
    pub out_slots: [UnsafeCell<ControlStepOutput>; SHM_CAP],
}

impl Sim2RealShmRing {
    pub fn init_in_place(&mut self) {
        self.hdr = ShmHeader {
            magic: SHM_MAGIC, version: SHM_VERSION, capacity: SHM_CAP as u32,
            input_bytes: size_of::<ControlStepInput>() as u32, output_bytes: size_of::<ControlStepOutput>() as u32, _pad: [0; 40],
        };
        for idx in [&self.cmd_head, &self.cmd_tail, &self.out_head, &self.out_tail] { idx.value.store(0, Ordering::Relaxed); }
    }

    #[inline]
    pub fn try_push_input(&self, inp: ControlStepInput) -> bool {
        let (head, tail) = (self.cmd_head.value.load(Ordering::Relaxed), self.cmd_tail.value.load(Ordering::Acquire));
        if head.wrapping_sub(tail) >= SHM_CAP as u64 { return false; }
        unsafe { core::ptr::write(self.cmd_slots[(head as usize) & SHM_MASK].get(), inp); }
        self.cmd_head.value.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop_input(&self) -> Option<ControlStepInput> {
        let (tail, head) = (self.cmd_tail.value.load(Ordering::Relaxed), self.cmd_head.value.load(Ordering::Acquire));
        if head == tail { return None; }
        let val = unsafe { core::ptr::read(self.cmd_slots[(tail as usize) & SHM_MASK].get()) };
        self.cmd_tail.value.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }

    #[inline]
    pub fn try_push_output(&self, out: ControlStepOutput) -> bool {
        let (head, tail) = (self.out_head.value.load(Ordering::Relaxed), self.out_tail.value.load(Ordering::Acquire));
        if head.wrapping_sub(tail) >= SHM_CAP as u64 { return false; }
        unsafe { core::ptr::write(self.out_slots[(head as usize) & SHM_MASK].get(), out); }
        self.out_head.value.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop_output(&self) -> Option<ControlStepOutput> {
        let (tail, head) = (self.out_tail.value.load(Ordering::Relaxed), self.out_head.value.load(Ordering::Acquire));
        if head == tail { return None; }
        let val = unsafe { core::ptr::read(self.out_slots[(tail as usize) & SHM_MASK].get()) };
        self.out_tail.value.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

#[cfg(unix)]
mod unix_mmap {
    use core::ffi::c_void;
    pub const PROT_RW: i32 = 3;
    pub const MAP_SHARED: i32 = 1;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

#[derive(Debug)]
pub struct MappedShmRing { ptr: *mut Sim2RealShmRing, #[allow(dead_code)] len: usize }
unsafe impl Send for MappedShmRing {}
unsafe impl Sync for MappedShmRing {}

impl MappedShmRing {
    #[cfg(unix)]
    pub fn open_or_create(path: &Path, init: bool) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let len = size_of::<Sim2RealShmRing>();
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)
            .map_err(|e| format!("shm open {}: {e}", path.display()))?;
        file.set_len(len as u64).map_err(|e| format!("shm resize: {e}"))?;
        let raw = unsafe { unix_mmap::mmap(core::ptr::null_mut(), len, unix_mmap::PROT_RW, unix_mmap::MAP_SHARED, file.as_raw_fd(), 0) };
        if raw.is_null() || raw as isize == -1 { return Err("mmap failed".to_string()); }
        let mapped = Self { ptr: raw.cast::<Sim2RealShmRing>(), len };
        if init {
            unsafe { (*mapped.ptr).init_in_place(); }
        } else {
            let h = &mapped.ring().hdr;
            if h.magic != SHM_MAGIC || h.version != SHM_VERSION || h.capacity != SHM_CAP as u32
                || h.input_bytes != size_of::<ControlStepInput>() as u32
                || h.output_bytes != size_of::<ControlStepOutput>() as u32
            {
                return Err("shm header ABI mismatch (magic/version/capacity/sizes)".to_string());
            }
        }
        Ok(mapped)
    }

    #[cfg(not(unix))]
    pub fn open_or_create(_path: &Path, _init: bool) -> Result<Self, String> {
        Err("shm requires unix mmap".to_string())
    }

    #[inline]
    pub fn ring(&self) -> &Sim2RealShmRing { unsafe { &*self.ptr } }
}

impl Drop for MappedShmRing {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() { unsafe { let _ = unix_mmap::munmap(self.ptr.cast(), self.len); } }
    }
}
