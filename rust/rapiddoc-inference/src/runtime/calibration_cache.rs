use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

const AGE: Duration = Duration::from_secs(30 * 86400);

fn hardware() -> Option<String> {
    static ID: OnceLock<Option<String>> = OnceLock::new();
    ID.get_or_init(detect_hardware).clone()
}

fn detect_hardware() -> Option<String> {
    let mut hash = Sha256::new();
    hash.update(std::env::consts::OS);
    hash.update(std::env::consts::ARCH);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        hash.update(std::env::var("PROCESSOR_IDENTIFIER").ok()?);
        let reg = PathBuf::from(std::env::var_os("SystemRoot")?).join("System32/reg.exe");
        for field in ["DriverDesc", "DriverVersion"] {
            let value = std::process::Command::new(&reg)
                    .args(["query",r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}","/s","/v",field])
                    .creation_flags(0x08000000).output().ok()?;
            if !value.status.success() {
                return None;
            }
            hash.update(value.stdout);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let cpu = fs::read_to_string("/proc/cpuinfo").ok()?;
        for line in cpu
            .lines()
            .filter(|l| l.starts_with("model name") || l.starts_with("CPU part"))
        {
            hash.update(line);
        }
        let mut adapters = Vec::new();
        for entry in fs::read_dir("/sys/class/drm").ok()?.flatten() {
            let path = entry.path().join("device");
            if !path.join("vendor").is_file() {
                continue;
            }
            adapters.push((
                path.canonicalize().ok()?,
                fs::read(path.join("vendor")).ok()?,
                fs::read(path.join("device")).ok()?,
                fs::read(path.join("driver/module/version")).ok(),
            ));
        }
        if adapters.is_empty() {
            return None;
        }
        adapters.sort();
        hash.update(format!("{adapters:?}"));
        hash.update(fs::read("/proc/sys/kernel/osrelease").ok()?);
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args([
                "-n",
                "hw.model",
                "machdep.cpu.brand_string",
                "kern.osversion",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        hash.update(out.stdout);
    }
    Some(format!("{:x}", hash.finalize()))
}

pub(super) fn key(
    runtime: &Path,
    plugin: Option<&Path>,
    device: &str,
    sha: &str,
    threads: usize,
    cpu_spinning: bool,
) -> Option<String> {
    let mut hash = Sha256::new();
    hash.update(format!(
        "rust-v2|{device}|{sha}|{threads}|{cpu_spinning}|{}|{}",
        hardware()?,
        std::thread::available_parallelism().ok()?
    ));
    for file in std::iter::once(runtime).chain(plugin) {
        let meta = file.metadata().ok()?;
        hash.update(format!(
            "{:?}|{}|{:?}",
            file.canonicalize().ok()?,
            meta.len(),
            meta.modified().ok()?
        ));
    }
    for name in [
        "OMP_NUM_THREADS",
        "CUDA_VISIBLE_DEVICES",
        "VK_ICD_FILENAMES",
        "DRI_PRIME",
    ] {
        hash.update(format!("{:?}", std::env::var_os(name)));
    }
    Some(format!("{:x}", hash.finalize()))
}

pub(super) fn path(key: &str, scope: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("RAPID_DOC_CALIBRATION_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|h| h.join(".cache/rapid_doc/calibration")))?;
    let hash = Sha256::digest(format!("{key}|{scope}"));
    Some(dir.join(format!("rust-{hash:x}.json")))
}

pub(super) fn read(path: &Path) -> Option<bool> {
    let file = fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > 64 || meta.modified().ok()?.elapsed().ok()? >= AGE {
        return None;
    }
    use std::io::Read;
    let mut bytes = Vec::new();
    file.take(65).read_to_end(&mut bytes).ok()?;
    match bytes.as_slice() {
        br#"{"decision":"gpu"}"# => Some(true),
        br#"{"decision":"cpu"}"# => Some(false),
        _ => None,
    }
}

pub(super) fn write(path: &Path, gpu: bool) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(dir)?;
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&tmp)?;
    let result = file.write_all(if gpu {
        br#"{"decision":"gpu"}"#
    } else {
        br#"{"decision":"cpu"}"#
    });
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_and_unwritable_cache() {
        let dir = std::env::temp_dir().join(format!(
            "rd-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let p = dir.join("model.json");
        assert_eq!(read(&p), None);
        write(&p, true).unwrap();
        assert_eq!(read(&p), Some(true));
        write(&p, false).unwrap();
        assert_eq!(read(&p), Some(false));
        assert!(write(&p.join("not-a-directory"), true).is_err());
        fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - AGE)
            .unwrap();
        assert_eq!(read(&p), None);
        fs::write(&p, b"bad").unwrap();
        assert_eq!(read(&p), None);
        fs::remove_file(p).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
