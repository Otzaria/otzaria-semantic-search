//! Positioned reads and writes of large files without mapping them, and the write-back
//! pacing of a long write: mapped pages count in a process's resident set on every OS,
//! read pages do not.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes written between two flushes ([`Pacer`]).
pub(crate) const SYNC_EVERY: u64 = 32 << 20;

#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, at)
}

#[cfg(unix)]
pub(crate) fn write_all_at(file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, at)
}

#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, at) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                at += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn write_all_at(file: &File, mut buf: &[u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_write(buf, at) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => {
                buf = &buf[n..];
                at += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Ask the OS to drop `file`'s cached pages in `at..at + len` (`len` 0: to the end). Only
/// clean pages go, so a write is flushed first. Linux and Android; elsewhere nothing.
pub(crate) fn drop_cached(file: &File, at: u64, len: u64) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: advice only, on a descriptor this file owns.
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                at as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (file, at, len);
}

/// Flushes a file being written every [`SYNC_EVERY`] bytes and drops its written pages, so
/// dirty page cache never piles up (the `bytes_per_sync` practice). Shared by threads.
pub(crate) struct Pacer<'a> {
    file: &'a File,
    unsynced: AtomicU64,
}

impl<'a> Pacer<'a> {
    pub fn new(file: &'a File) -> Self {
        Self {
            file,
            unsynced: AtomicU64::new(0),
        }
    }

    /// `len` more bytes written.
    pub fn wrote(&self, len: u64) -> io::Result<()> {
        if self.unsynced.fetch_add(len, Ordering::Relaxed) + len >= SYNC_EVERY {
            self.unsynced.store(0, Ordering::Relaxed);
            self.file.sync_data()?;
            drop_cached(self.file, 0, 0);
        }
        Ok(())
    }

    pub fn finish(&self) -> io::Result<()> {
        self.file.sync_all()?;
        drop_cached(self.file, 0, 0);
        Ok(())
    }
}

/// Drops the pages of a file being read sequentially, every [`SYNC_EVERY`] bytes behind.
pub(crate) struct ReadBehind<'a> {
    file: &'a File,
    from: u64,
}

impl<'a> ReadBehind<'a> {
    pub fn new(file: &'a File, from: u64) -> Self {
        Self { file, from }
    }

    /// Everything before `at` is read.
    pub fn read_to(&mut self, at: u64) {
        if at >= self.from + SYNC_EVERY {
            drop_cached(self.file, self.from, at - self.from);
            self.from = at;
        }
    }
}

/// A large working buffer the OS takes back the moment it is dropped — an anonymous map —
/// whatever the allocator would keep of freed memory.
pub(crate) struct Scratch(memmap2::MmapMut);

impl Scratch {
    pub fn new(len: usize) -> io::Result<Self> {
        memmap2::MmapMut::map_anon(len.max(1)).map(Self)
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}
