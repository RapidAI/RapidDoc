use rapiddoc_inference::{Device, Model};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

#[test]
fn device_names_and_aliases() {
    for (name, device) in [
        ("cpu", Device::Cpu),
        (" Auto ", Device::Auto),
        ("cuda:0", Device::Cuda),
        ("dml:0", Device::DirectML),
        ("DirectML", Device::DirectML),
        ("webgpu", Device::WebGPU),
    ] {
        assert_eq!(name.parse::<Device>().unwrap(), device);
        assert_eq!(device.name().parse::<Device>().unwrap(), device);
    }
    for name in ["", "cuda:1", "dml:-1", "webgpu:9", "gpu", "npu"] {
        assert!(name.parse::<Device>().is_err());
    }
}

// Run each ORT distribution in a separate process. Exercise two successive
// runs to check both the calibration path and steady-state execution.
#[test]
#[ignore = "requires RAPIDDOC_ONNXRUNTIME_LIBRARY and RAPID_DOC_DEVICE_MODE"]
fn orientation_matches_cpu() {
    let runtime = PathBuf::from(std::env::var_os("RAPIDDOC_ONNXRUNTIME_LIBRARY").unwrap());
    let requested = std::env::var("RAPID_DOC_DEVICE_MODE")
        .unwrap()
        .parse::<Device>()
        .unwrap();
    let orientation = rapiddoc_inference::model_store::Catalog::bundled()
        .unwrap()
        .resolve("orientation", None, None, true)
        .unwrap();
    let load = |device| {
        Model::load(
            &runtime,
            &orientation.path,
            &orientation.sha256,
            device,
            2,
            1_000_000,
        )
        .unwrap()
    };
    let mut cpu = load(Device::Cpu);
    let mut model = load(requested);
    eprintln!("initial device: {:?}", model.device);
    for value in [0.0, 0.5] {
        let run = |m: &mut Model| {
            m.run(vec![1, 3, 224, 224], vec![value; 3 * 224 * 224])
                .unwrap()
        };
        let expected = run(&mut cpu);
        let actual = run(&mut model);
        assert_eq!(expected.len(), actual.len());
        for (name, output) in expected {
            assert_eq!(output.shape, actual[&name].shape);
            assert!(output
                .values
                .iter()
                .zip(&actual[&name].values)
                .all(|(a, b)| (a - b).abs() < 1e-4 + 1e-3 * a.abs()));
        }
    }
    eprintln!("final device: {:?}", model.device);
    if requested != Device::Auto {
        assert_eq!(model.device, requested);
    }
    if let Ok(expected) = std::env::var("RAPIDDOC_EXPECT_DEVICE") {
        assert_eq!(model.device.name(), expected);
    }
}

#[test]
#[ignore = "requires RAPIDDOC_ONNXRUNTIME_LIBRARY, RAPID_DOC_DEVICE_MODE and RAPID_MODELS_DIR"]
fn loop_decoders_keep_original_model_outputs() {
    use rapiddoc_inference::named::{Input, Output};
    use std::collections::BTreeMap;

    let runtime = PathBuf::from(std::env::var_os("RAPIDDOC_ONNXRUNTIME_LIBRARY").unwrap());
    let models = PathBuf::from(std::env::var_os("RAPID_MODELS_DIR").unwrap());
    let device = std::env::var("RAPID_DOC_DEVICE_MODE")
        .unwrap()
        .parse::<Device>()
        .unwrap();
    let load = |name: &str, device| {
        let model = models.join(name);
        let sha = format!("{:x}", Sha256::digest(std::fs::read(&model).unwrap()));
        Model::load(&runtime, &model, &sha, device, 2, 32_000_000).unwrap()
    };

    let tokens = |d| {
        let mut model = load("pp_formulanet_plus_m.onnx", d);
        let mut outputs = model
            .run_named(BTreeMap::from([(
                "x".into(),
                Input {
                    shape: vec![1, 1, 384, 384],
                    values: vec![0.5; 384 * 384],
                },
            )]))
            .unwrap();
        let Some(Output::Int64 { shape, values }) = outputs.remove("fetch_name_0") else {
            panic!("expected decoder token output");
        };
        assert!(!values.is_empty());
        (shape, values)
    };
    assert_eq!(tokens(Device::Cpu), tokens(device));
    let table = |d| {
        let mut model = load("slanet-plus.onnx", d);
        model
            .run_table(vec![1, 3, 488, 488], vec![0.25; 3 * 488 * 488])
            .unwrap()
    };
    let cpu = table(Device::Cpu);
    let gpu = table(device);
    assert_eq!(cpu.len(), 2);
    assert_eq!(gpu.len(), 2);
    for (name, output) in cpu {
        assert_eq!(output.shape, gpu[&name].shape);
        assert!(output
            .values
            .iter()
            .zip(&gpu[&name].values)
            .all(|(a, b)| (a - b).abs() < 1e-4 + 1e-3 * a.abs()));
    }
}
