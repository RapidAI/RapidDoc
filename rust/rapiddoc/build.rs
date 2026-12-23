// Optional build-time runtime delivery; never downloads from a parsing thread.
#[cfg(feature = "download-runtime")]
#[path = "build/runtime.rs"]
mod runtime;
#[cfg(all(feature = "bundled-runtime", not(feature = "download-runtime")))]
#[path = "build/bundle.rs"]
mod bundle;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
    println!("cargo:rerun-if-changed=build/runtime.rs");
    println!("cargo:rerun-if-changed=build/bundle.rs");
    println!("cargo:rerun-if-changed=build/native.sha256");
    println!("cargo:rerun-if-env-changed=RAPIDDOC_NATIVE_ARCHIVE");
    #[cfg(all(feature = "bundled-runtime", not(feature = "download-runtime")))]
    bundle::install().unwrap_or_else(|e| panic!("Native SDK delivery failed: {e}"));
    println!("cargo:rerun-if-env-changed=RAPIDDOC_ORT_ARCHIVE");
    #[cfg(feature = "download-runtime")]
    runtime::install().unwrap_or_else(|e| panic!("ORT runtime delivery failed: {e}"));
}
