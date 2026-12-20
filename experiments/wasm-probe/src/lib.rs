#[allow(dead_code)]
#[path = "../../../rust/rapiddoc-inference/src/ocr/ctc.rs"]
mod ctc;
use ort::{
    session::{Session, RunOptions},
    value::Tensor,
};
use wasm_bindgen::prelude::*;

fn error(e: impl std::fmt::Debug) -> JsValue {
    JsValue::from_str(&format!("{e:?}"))
}

#[wasm_bindgen]
pub struct Engine(ort::environment::Environment);
#[wasm_bindgen]
pub async fn setup(base: String) -> Result<Engine, JsValue> {
    let dist = ort_web::Dist::new(base).with_binary_name("ort-wasm-simd-threaded.wasm");
    ort::set_api(ort_web::api(dist).await.map_err(error)?);

    Ok(Engine(
        ort::init().with_telemetry(false).build().map_err(error)?,
    ))
}

#[wasm_bindgen]
impl Engine {
    pub async fn infer(
        &self,
        model: Vec<u8>,
        pixels: Vec<f32>,
        h: usize,
        w: usize,
        alphabet: String,
    ) -> Result<String, JsValue> {
        let mut session = Session::builder(&self.0)
            .map_err(error)?
            .commit_from_memory(&model)
            .await
            .map_err(error)?;
        let tensor = Tensor::from_array(([1, 3, h, w], pixels)).map_err(error)?;
        let options = RunOptions::new().map_err(error)?;
        let mut outputs = session
            .run_async(ort::inputs![tensor], &options)
            .await
            .map_err(error)?;
        ort_web::sync_outputs(&mut outputs).await.map_err(error)?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(error)?;
        if alphabet.is_empty() {
            if shape[..] != [1, 1, h as i64, w as i64] || !data.iter().all(|x| x.is_finite()) {
                return Err(error(shape));
            }
            let mut bounds = [w, h, 0, 0];
            for (i, &value) in data.iter().enumerate() {
                if value > 0.5 {
                    bounds[0] = bounds[0].min(i % w);
                    bounds[1] = bounds[1].min(i / w);
                    bounds[2] = bounds[2].max(i % w + 1);
                    bounds[3] = bounds[3].max(i / w + 1);
                }
            }
            if bounds[2] == 0 {
                return Err(error("no text detected"));
            }
            let peak = data
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .to_string();
            return Ok(format!("[{peak},{bounds:?}]"));
        }
        if shape.len() != 3 || shape[0] != 1 {
            return Err(error(shape));
        }
        let mut keys = vec![String::new()];
        keys.extend(alphabet.split('\n').map(String::from));
        keys.push(" ".into());
        let lines =
            ctc::decode(1, shape[1] as usize, shape[2] as usize, data, &keys).map_err(error)?;
        Ok(lines[0].text.clone())
    }
}
