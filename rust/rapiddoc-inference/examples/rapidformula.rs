//! Crop-only comparison. Input contains consecutive 384x384 little-endian FP32 images.
use rapiddoc_inference::{Model, Device};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    time::Instant,
    path::Path,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 6 || (args.len() > 6 && !args[5].ends_with(".png")) {
        return Err("usage: rapidformula ORT_LIBRARY MODEL DEVICE THREADS COUNT_OR_PNG".into());
    }
    let mut m = Model::load(
        Path::new(&args[1]),
        Path::new(&args[2]),
        &format!("{:x}", Sha256::digest(std::fs::read(&args[2])?)),
        args[3].parse::<Device>().map_err(|e| format!("{e:?}"))?,
        args[4].parse()?,
        100_000_000,
    )
    .map_err(|e| format!("{e:?}"))?;
    // Repeated crop lists on stdin keep a single model alive for benchmarking.
    if args[5] == "--png-batches" {
        // Use the same cumulative page budget as the document pipeline.
        let _scope = rapiddoc_core::resources::python_compatible();
        for line in std::io::stdin().lines() {
            let paths: Vec<String> = serde_json::from_str(&line?)?;
            let images = paths.iter().map(std::fs::read).collect::<Result<Vec<_>, _>>()?;
            let t = Instant::now();
            let rows = m.recognize_formula_batch_png(&images, 32).map_err(|e| format!("{e:?}"))?;
            println!("{}", serde_json::to_string(&(t.elapsed().as_secs_f64(), rows))?);
        }
        return Ok(());
    }
    if args[5].ends_with(".png") {
        let mut texts = Vec::new();
        for paths in args[5..].chunks(1) {
            let images = paths
                .iter()
                .map(std::fs::read)
                .collect::<Result<Vec<_>, _>>()?;
            texts.extend(
                m.recognize_formula_batch_png(&images, 1)
                    .map_err(|e| format!("{e:?}"))?,
            );
        }
        println!("{}", serde_json::to_string(&texts)?);
        return Ok(());
    }
    let mut raw = vec![0; 384 * 384 * 4];
    let mut stdin = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    for _ in 0..args[5].parse::<usize>()? {
        stdin.read_exact(&mut raw)?;
        let x = raw
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        let t = Instant::now();
        let ids = m.rapidformula_tokens(&x).map_err(|e| format!("{e:?}"))?;
        writeln!(out, "[{}, {:?}]", t.elapsed().as_secs_f64(), ids)?;
    }
    Ok(())
}
