//! Bound the number of independent documents, never regroup recognition inputs.
#[cfg(not(windows))]
use std::{fs, path::Path};

#[cfg(not(windows))]
fn read_number(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(windows)]
fn available_gib() -> Option<u64> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        remaining: [u64; 5],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status {
        length: std::mem::size_of::<Status>() as u32,
        load: 0,
        total: 0,
        available: 0,
        remaining: [0; 5],
    };
    // SAFETY: Status is a writable MEMORYSTATUSEX with dwLength initialized.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.available >> 30)
}

#[cfg(not(windows))]
fn available_gib() -> Option<u64> {
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let kb = info
        .lines()
        .find_map(|s| s.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let mut bytes = kb.saturating_mul(1024);
    for (limit, usage) in [
        ("memory.max", "memory.current"),
        (
            "memory/memory.limit_in_bytes",
            "memory/memory.usage_in_bytes",
        ),
    ] {
        let root = Path::new("/sys/fs/cgroup");
        if let (Some(cap), Some(used)) = (
            read_number(&root.join(limit)),
            read_number(&root.join(usage)),
        ) {
            bytes = bytes.min(cap.saturating_sub(used));
        }
    }
    Some(bytes >> 30)
}

// Query only on multi-document CUDA calls. Do not initialize a CUDA context.
fn gpu_mib() -> Option<u64> {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let mut cmd = Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) => return None,
            Ok(None) if start.elapsed() < Duration::from_secs(1) => {
                std::thread::sleep(Duration::from_millis(5))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    // Use the minimum when CUDA_VISIBLE_DEVICES remaps physical ordinals.
    String::from_utf8(output.stdout)
        .ok()?
        .lines()
        .map(|s| s.trim().parse().ok())
        .collect::<Option<Vec<u64>>>()?
        .into_iter()
        .min()
}

fn limits(cores: usize, ram: u64, cuda: bool, free: Option<u64>) -> (usize, usize) {
    let cap = if cuda {
        match free {
            Some(12288..) if cores >= 8 => 4,
            Some(6144..) if cores >= 4 => 2,
            _ => 1,
        }
    } else if cores >= 20 {
        4
    } else if cores >= 4 {
        2
    } else {
        1
    };
    let workers = cap.min(match ram {
        16.. => 4,
        8.. => 2,
        6.. if !cuda => 2,
        _ => 1,
    });
    (workers, workers * if ram >= 16 { 4 } else { 2 })
}

/// Document workers and submission batch size for one SDK call.
pub fn document_schedule(device: &str, count: usize) -> (usize, usize) {
    if count < 2 {
        return (1, 1);
    }
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let ram = available_gib().unwrap_or(0);
    let cuda = match device.split(':').next() {
        Some("cuda") => true,
        Some("auto") => cfg!(feature = "cuda"),
        Some("cpu") => false,
        _ => return (1, 1),
    };
    let free = if cuda && ram >= 8 { gpu_mib() } else { None };
    let (workers, batch) = limits(cores, ram, cuda, free);
    (workers.min(count), batch.min(count))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_resource_caps() {
        assert_eq!(limits(24, 24, false, None), (4, 16));
        assert_eq!(limits(8, 10, false, None), (2, 4));
        assert_eq!(limits(4, 7, false, None), (2, 4));
        assert_eq!(limits(4, 3, false, None), (1, 2));
        assert_eq!(limits(4, 7, true, Some(12288)), (1, 2));
        assert_eq!(limits(24, 5, true, Some(22000)), (1, 2));
        assert_eq!(limits(8, 24, true, Some(7000)), (2, 8));
        assert_eq!(limits(24, 24, true, None), (1, 4));
        assert_eq!(document_schedule("cpu", 0), (1, 1));
    }
}
