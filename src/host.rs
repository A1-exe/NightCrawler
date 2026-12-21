// Calls into the host kernel that the standard library does not offer

use std::ffi::{c_char, c_int, c_void};

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const PROT_EXEC: c_int = 4;
const MAP_SHARED: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_NORESERVE: c_int = 0x4000;
const MADV_POPULATE_READ: c_int = 22;
const MADV_POPULATE_WRITE: c_int = 23;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    fn ftruncate(fd: c_int, len: i64) -> c_int;
    fn close(fd: c_int) -> c_int;
}

fn check(at: *mut c_void, what: &str) -> *mut u8 {
    if at as isize == -1 { panic!("Cannot map {what}: {}", std::io::Error::last_os_error()); }
    at as *mut u8
}

// Zeroed memory that costs nothing until something touches it
pub struct Pages {
    pub base: *mut u8,
    pub len: usize,
}

// SAFETY: the owner decides who may touch the pages, as with any raw buffer
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}

impl Pages {
    pub fn try_new(len: usize) -> Option<Self> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
        let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, flags, -1, 0) };
        (base as isize != -1).then_some(Self { base: base as *mut u8, len })
    }

    pub fn new(len: usize) -> Self {
        Self::try_new(len).unwrap_or_else(|| panic!("Cannot map guest memory: {}", std::io::Error::last_os_error()))
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut c_void, self.len); }
    }
}

// Memory for generated code. One mapping accepts writes and the other one
// executes, so no page ever allows both.
pub struct CodePages {
    pub write: *mut u8,
    pub exec: *const u8,
    pub len: usize,
}

unsafe impl Send for CodePages {}

impl CodePages {
    pub fn new(len: usize) -> Self {
        unsafe {
            let fd = memfd_create(c"nightcrawler-code".as_ptr(), 0);
            if fd < 0 || ftruncate(fd, len as i64) != 0 {
                panic!("Cannot create memory for code: {}", std::io::Error::last_os_error());
            }
            let null = std::ptr::null_mut();
            let write = check(mmap(null, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0), "code");
            let exec = check(mmap(null, len, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0), "code");
            close(fd);
            Self { write, exec, len }
        }
    }

    // Fault in `len` bytes at `offset` on both mappings ahead of use. Ignore
    // errors because older kernels lack MADV_POPULATE_*.
    pub fn populate(&self, offset: usize, len: usize) {
        debug_assert!(offset + len <= self.len);
        unsafe {
            madvise(self.write.add(offset) as *mut c_void, len, MADV_POPULATE_WRITE);
            madvise(self.exec.add(offset) as *mut c_void, len, MADV_POPULATE_READ);
        }
    }
}

impl Drop for CodePages {
    fn drop(&mut self) {
        unsafe {
            munmap(self.write as *mut c_void, self.len);
            munmap(self.exec as *mut c_void, self.len);
        }
    }
}
