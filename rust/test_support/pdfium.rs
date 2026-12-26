//! Resolve the SDK library or the locally installed pypdfium2 test dependency.
use std::{env, path::PathBuf, process::Command, sync::OnceLock};

pub fn library() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(resolve).clone()
}

fn resolve() -> PathBuf {
    if let Some(path) = env::var_os("RAPIDDOC_PDFIUM_LIBRARY") {
        return path.into();
    }
    let name = format!(
        "{}pdfium{}",
        env::consts::DLL_PREFIX,
        env::consts::DLL_SUFFIX
    );
    if let Some(root) = option_env!("RAPIDDOC_BUNDLED_ORT_DIR") {
        let path = PathBuf::from(root).join(name.replace("pdfium", "rapiddoc_pdfium"));
        if path.is_file() {
            return path;
        }
    }
    let venv = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.venv");
    let python = venv.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    });
    for exe in [python, "python".into(), "python3".into()] {
        if let Ok(out) = Command::new(exe)
            .args([
                "-c",
                "import pathlib,pypdfium2_raw; print(pathlib.Path(pypdfium2_raw.__file__).parent)",
            ])
            .output()
        {
            let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join(&name);
            if out.status.success() && path.is_file() {
                return path;
            }
        }
    }
    panic!("Install pypdfium2 or set RAPIDDOC_PDFIUM_LIBRARY to the PDFium shared library");
}
