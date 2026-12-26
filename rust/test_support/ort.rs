use std::{env, path::PathBuf, process::Command};

pub fn library() -> PathBuf {
    if let Some(path) = env::var_os("RAPIDDOC_ONNXRUNTIME_LIBRARY") {
        return path.into();
    }
    let venv = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.venv");
    let python = venv.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    });
    for exe in [python, "python".into(), "python3".into()] {
        if let Ok(out) = Command::new(exe)
            .args(["-c", "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('onnxruntime').origin).parent / 'capi')"])
            .output()
        {
            if !out.status.success() {
                continue;
            }
            let folder = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            if let Ok(files) = folder.read_dir() {
                for file in files.flatten() {
                    let name = file.file_name();
                    let name = name.to_string_lossy();
                    if name == "onnxruntime.dll" || name.starts_with("libonnxruntime.so")
                        || (name.starts_with("libonnxruntime.") && name.ends_with(".dylib"))
                    {
                        return file.path();
                    }
                }
            }
        }
    }
    panic!("Install onnxruntime or set RAPIDDOC_ONNXRUNTIME_LIBRARY");
}
