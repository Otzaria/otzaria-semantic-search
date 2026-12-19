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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic::oxv::testing::TempDir;
    use std::fs::OpenOptions;

    #[test]
    fn independent_handles_exclude_each_other_and_release_the_lock() {
        let dir = TempDir::new("file_lock");
        let path = dir.join("lock");
        let first = File::create(&path).unwrap();
        let second = OpenOptions::new().write(true).open(&path).unwrap();
        let third = OpenOptions::new().write(true).open(&path).unwrap();

        try_lock(&first).unwrap();
        assert!(matches!(try_lock(&second), Err(TryLockError::WouldBlock)));

        // Explicit unlock must release the lock even while the handle remains open.
        unlock(&first).unwrap();
        try_lock(&second).unwrap();
        drop(first);
        assert!(matches!(try_lock(&third), Err(TryLockError::WouldBlock)));

        // Closing the holder must also release it.
        drop(second);
        try_lock(&third).unwrap();
        unlock(&third).unwrap();
    }
}
