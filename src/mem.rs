// Memory for weights: VRAM in big blocks, RAM in one piece, page-locked as far as Windows allows it.
use crate::hip::{self, Ptr};

/// Bump allocator over 64 MiB VRAM blocks.
pub struct Vram { cur: Ptr, left: usize, pub total: usize, /// only counts: nothing is taken, and what `get` returns is no address
    pub dry: bool }
impl Vram {
    pub fn new() -> Vram { Vram { cur: 0, left: 0, total: 0, dry: false } }
    pub fn counting() -> Vram { Vram { dry: true, ..Vram::new() } }
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        let take = |n: usize| if self.dry { 1 << 20 } else { hip::malloc(n) };
        if n >= 8 << 20 { let p = take(n); self.total += n; return p; }
        if n > self.left { self.cur = take(64 << 20); self.left = 64 << 20; self.total += 64 << 20; }
        let p = self.cur;
        self.cur += n as Ptr;
        self.left -= n;
        p
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" { fn VirtualAlloc(p: *mut u8, n: usize, kind: u32, prot: u32) -> *mut u8; fn VirtualFree(p: *mut u8, n: usize, kind: u32) -> i32; }
#[cfg(not(windows))]
extern "C" { fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8; fn munmap(addr: *mut u8, len: usize) -> i32; }
/// Releases a block from `big_host`.
fn free_host(p: *mut u8, n: usize) {
    #[cfg(windows)] unsafe { let _ = n; VirtualFree(p, 0, 0x8000) };
    #[cfg(not(windows))] unsafe { munmap(p, n) };
}
pub const ENGINE_PINS: usize = 1 << 30; // more than the loader's and the engine's own page-locked buffers take
/// Windows limits how much RAM one program may page-lock: 76 GiB on a PC with 96, about 46.5 on one with 64. So what the GPU reads
/// directly comes first, then the experts: they are only ever copied. If not all fit, the draft head's stay behind, which reading a
/// prompt never needs.
pub fn gpu_host(n: usize) -> Result<(*mut u8, Ptr), String> {
    let p = big_host(n)?;
    Ok((p, hip::host_register(p, n).map_err(|e| format!("page-locking RAM: {e}"))?))
}
/// Whether gigabytes of experts are page-locked: the first suspect if the driver gives up.
pub static MUCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Says how it went: `n` bytes are page-locked, `left` experts are not.
pub fn told(n: usize, left: usize, t: std::time::Instant) {
    if n >= 4 << 30 { MUCH.store(true, std::sync::atomic::Ordering::Relaxed); }
    eprintln!("  page-locked {:.1} GiB of RAM in {:.1} s{}", n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
        if left > 0 { format!("; Windows allows no more, {left} experts take a detour") } else { String::new() });
}
/// RAM in whole pages, to be page-locked.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    // Windows: MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE. Linux: PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS.
    #[cfg(windows)] let p = unsafe { VirtualAlloc(std::ptr::null_mut(), n, 0x3000, 4) };
    #[cfg(not(windows))] let p = unsafe { mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0) };
    if p.is_null() || (!cfg!(windows) && p as isize == -1) { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    // Give the kernel the hint before HIP pins the expert mapping. Skip small
    // allocations, including the temporary page-lock reserve.
    #[cfg(target_os = "linux")]
    if n >= 2usize << 30 && std::env::var("PYROCLAST_HUGEPAGES").as_deref() == Ok("1") {
        extern "C" { fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32; }
        const MADV_HUGEPAGE: i32 = 14;
        if unsafe { madvise(p, n, MADV_HUGEPAGE) } != 0 {
            eprintln!("  huge page request failed, continuing with normal pages: {}", std::io::Error::last_os_error());
        }
    }
    Ok(p)
}
/// Page-locks `parts` pieces of `each` bytes from `p` on, as long as Windows allows it and would allow `spare` bytes more.
/// Returns how many it got.
pub fn lock(p: *mut u8, parts: usize, each: usize, spare: usize) -> usize {
    assert!(each % 4096 == 0);
    let Ok(hold) = big_host(spare) else { return 0 };
    let held = hip::host_register(hold, spare).is_ok();
    // PYROCLAST_LOCK: GiB at most, for PCs whose driver does not cope with more, and to try what a PC with less RAM does
    let parts = std::env::var("PYROCLAST_LOCK").ok().and_then(|v| v.parse::<f64>().ok()).map_or(parts, |g| parts.min((g * (1u64 << 30) as f64) as usize / each));
    let n = if held { (0..parts).take_while(|i| hip::host_register(unsafe { p.add(i * each) }, each).is_ok()).count() } else { 0 };
    if held { hip::host_unregister(hold); }
    free_host(hold, spare);
    n
}
