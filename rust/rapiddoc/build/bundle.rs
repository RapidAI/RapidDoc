use sha2::{Digest, Sha256};
use std::{env, error::Error, fs, io, path::PathBuf};

pub fn install() -> Result<(), Box<dyn Error>> {
    let lock = include_str!("native.sha256");
    if !lock
        .lines()
        .any(|line| !line.starts_with('#') && !line.is_empty())
    {
        return Ok(()); // Unreleased workspace; native packages are built from it.
    }
    let platform = match env::var("TARGET")?.as_str() {
        "x86_64-pc-windows-msvc" => "windows-x86_64",
        "aarch64-pc-windows-msvc" => "windows-aarch64",
        "x86_64-unknown-linux-gnu" => "linux-x86_64",
        "aarch64-unknown-linux-gnu" => "linux-aarch64",
        "x86_64-apple-darwin" => "macos-x86_64",
        "aarch64-apple-darwin" => "macos-aarch64",
        _ => return Ok(()),
    };
    let version = env::var("CARGO_PKG_VERSION")?;
    let name = format!("rapiddoc-native-{version}-{platform}.zip");
    let digest = lock
        .lines()
        .filter_map(|s| s.split_once("  "))
        .find(|(_, file)| *file == name)
        .ok_or("Missing native SDK checksum")?
        .0;
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("Missing OUT_DIR")?);
    let archive = out.join(&name);
    let valid = || -> io::Result<bool> {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(&archive)?, &mut hash)?;
        Ok(format!("{:x}", hash.finalize()) == digest)
    };
    if let Some(local) = env::var_os("RAPIDDOC_NATIVE_ARCHIVE") {
        println!("cargo:rerun-if-changed={}", PathBuf::from(&local).display());
        fs::copy(local, &archive)?;
    } else if !valid().unwrap_or(false) {
        let url =
            format!("https://github.com/RapidAI/RapidDoc/releases/download/sdk-v{version}/{name}");
        let mut response = ureq::get(&url).call()?;
        io::copy(
            &mut response.body_mut().as_reader(),
            &mut fs::File::create(&archive)?,
        )?;
    }
    if !valid()? {
        return Err("Native SDK SHA-256 mismatch".into());
    }
    let bundle = out.join(format!("native-{digest}"));
    let mut zip = zip::ZipArchive::new(fs::File::open(archive)?)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let relative = entry.enclosed_name().ok_or("Invalid SDK path")?;
        if !entry.is_file() || relative.starts_with("include") {
            continue;
        }
        let dest = bundle.join(relative);
        fs::create_dir_all(dest.parent().ok_or("Invalid SDK entry")?)?;
        io::copy(&mut entry, &mut fs::File::create(dest)?)?;
    }
    println!(
        "cargo:rustc-env=RAPIDDOC_BUNDLED_ORT_DIR={}",
        bundle.display()
    );
    Ok(())
}
