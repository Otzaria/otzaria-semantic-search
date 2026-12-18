//! Exclusive advisory locks on whole files. `std`'s `File::try_lock` is `Unsupported` on
//! Android, whose libc has the same `flock` `std` uses on Linux.

use std::fs::{File, TryLockError};
use std::io;

/// Take the lock without waiting.
pub(crate) fn try_lock(file: &File) -> Result<(), TryLockError> {
    #[cfg(target_os = "android")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor stays open while `file` is borrowed.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        Err(if error.kind() == io::ErrorKind::WouldBlock {
            TryLockError::WouldBlock
        } else {
            TryLockError::Error(error)
        })
    }
    #[cfg(not(target_os = "android"))]
    file.try_lock()
}

pub(crate) fn unlock(file: &File) -> io::Result<()> {
    #[cfg(target_os = "android")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: as in `try_lock`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(target_os = "android"))]
    file.unlock()
}
