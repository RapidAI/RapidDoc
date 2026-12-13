//! Optional package-private Windows CRT. No downloads or host installation changes.
//! The guard is deliberately thread-bound and never spans host progress callbacks.
use rapiddoc_core::Error;
use std::path::Path;

#[cfg(not(windows))]
pub(crate) fn activate(_: &Path) -> Result<(), Error> {
    Ok(())
}

#[cfg(windows)]
pub(crate) use windows::activate;

#[cfg(windows)]
mod windows {
    use super::*;
    use crate::error;
    use rapiddoc_core::ErrorCode;
    use std::{ffi::c_void, marker::PhantomData, os::windows::ffi::OsStrExt, ptr, rc::Rc};

    #[repr(C)]
    struct ActCtx {
        size: u32,
        flags: u32,
        source: *const u16,
        arch: u16,
        lang: u16,
        directory: *const u16,
        resource: *const u16,
        app: *const u16,
        module: *mut c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetModuleFileNameW(module: *mut c_void, path: *mut u16, len: u32) -> u32;
        fn CreateActCtxW(ctx: *const ActCtx) -> *mut c_void;
        fn ActivateActCtx(handle: *mut c_void, cookie: *mut usize) -> i32;
        fn DeactivateActCtx(flags: u32, cookie: usize) -> i32;
        fn ReleaseActCtx(handle: *mut c_void);
    }

    // ORT 1.32.0 can crash during DLL initialization with the MSVC 14.36
    // loaded by older Windows JVMs. Check the actual loaded CRT, not JAVA_HOME.
    // Restrict this to the reproduced pair so other installations can proceed.
    fn check_external_runtime(runtime: &Path) -> Result<(), Error> {
        use sha2::{Digest, Sha256};
        use std::{ffi::OsString, os::windows::ffi::OsStringExt};
        fn digest(path: &Path) -> Option<String> {
            let mut file = std::fs::File::open(path).ok()?;
            let mut hash = Sha256::new();
            std::io::copy(&mut file, &mut hash).ok()?;
            Some(format!("{:x}", hash.finalize()))
        }
        if !runtime.metadata().is_ok_and(|m| m.len() == 22_668_640) {
            return Ok(());
        }
        let name: Vec<_> = "msvcp140.dll\0".encode_utf16().collect();
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return Ok(());
        }
        let mut path = vec![0u16; 32768];
        let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        if len == 0 || len >= path.len() {
            return Ok(());
        }
        let crt = OsString::from_wide(&path[..len]);
        if Path::new(&crt).metadata().is_ok_and(|m| m.len() == 578_384)
            && digest(Path::new(&crt)).as_deref()
            == Some("74892d9b4028c05debaf0b9b5d9dc6d22f7956fa7d7eee00c681318c26792823")
            && digest(runtime).as_deref()
                == Some("443c0065fcdba17618ddef05050308f4b471893c5c7da0337d6957c9073ad8a7")
        {
            return Err(error(ErrorCode::RuntimeUnavailable,
                "Incompatible preloaded MSVC 14.36 and ORT 1.32.0. Use a newer JDK or set RAPIDDOC_RUNTIME_DIR to the private CRT bundle prepared by scripts/migration/windows_ort_bundle.py."));
        }
        Ok(())
    }

    pub(crate) struct Guard {
        handle: *mut c_void,
        cookie: usize,
        // Windows activation cookies must be popped on the activating thread.
        _thread: PhantomData<Rc<()>>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe {
                DeactivateActCtx(0, self.cookie);
                ReleaseActCtx(self.handle);
            }
        }
    }

    pub(crate) fn activate(runtime: &Path) -> Result<Option<Guard>, Error> {
        // Only an explicitly prepared private bundle opts in. External ORT paths
        // and ordinary pip installations retain their own dependency resolution.
        let Some(directory) = runtime.parent().filter(|p| {
            p.file_name()
                .is_some_and(|n| n == "RapidDoc.Runtime.PrivateCRT")
        }) else {
            check_external_runtime(runtime)?;
            return Ok(None);
        };
        let manifest = directory.join("rapiddoc-ort.manifest");
        let path: Vec<u16> = manifest.as_os_str().encode_wide().chain(Some(0)).collect();
        let context = ActCtx {
            size: std::mem::size_of::<ActCtx>() as u32,
            flags: 0,
            source: path.as_ptr(),
            arch: 0,
            lang: 0,
            directory: ptr::null(),
            resource: ptr::null(),
            app: ptr::null(),
            module: ptr::null_mut(),
        };
        unsafe {
            let handle = CreateActCtxW(&context);
            if handle as isize == -1 {
                return Err(error(
                    ErrorCode::RuntimeUnavailable,
                    format!(
                        "Cannot create private ORT CRT context ({}): {}",
                        manifest.display(),
                        std::io::Error::last_os_error()
                    ),
                ));
            }
            let mut cookie = 0;
            if ActivateActCtx(handle, &mut cookie) == 0 {
                let cause = std::io::Error::last_os_error();
                ReleaseActCtx(handle);
                return Err(error(ErrorCode::RuntimeUnavailable, cause));
            }
            Ok(Some(Guard {
                handle,
                cookie,
                _thread: PhantomData,
            }))
        }
    }
}
