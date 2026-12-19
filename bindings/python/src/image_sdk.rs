use super::*;
use rapiddoc::models::{ImageModel, ModelResult, Options};

// Defer type initialization until the standalone image API is imported.
#[pyfunction]
pub fn image_engine_type(py: Python<'_>) -> Bound<'_, pyo3::types::PyType> {
    py.get_type::<ImageEngine>()
}

#[pyclass]
pub struct ImageEngine(Mutex<ImageModel>);

#[pyclass]
pub struct ImagePrediction(ModelResult);

#[pymethods]
impl ImageEngine {
    #[new]
    fn new(py: Python<'_>, task: &str, config: &str, resources: &str) -> PyResult<Self> {
        let parse = |e: serde_json::Error| PyValueError::new_err(e.to_string());
        let task =
            serde_json::from_value(serde_json::Value::String(task.to_owned())).map_err(parse)?;
        let cfg = serde_json::from_str(config).map_err(parse)?;
        let paths = serde_json::from_str(resources).map_err(parse)?;
        py.detach(move || ImageModel::new(task, cfg, paths))
            .map(|m| Self(Mutex::new(m)))
            .map_err(|e| python_error(py, e))
    }

    fn predict(
        &self,
        py: Python<'_>,
        images: Vec<Vec<u8>>,
        reading_order: bool,
        merge_fragments: bool,
    ) -> PyResult<Vec<ImagePrediction>> {
        py.detach(move || {
            let mut model = self.0.lock().map_err(|_| rapiddoc_core::Error {
                code: rapiddoc_core::ErrorCode::RuntimeUnavailable,
                message: "Image model lock poisoned".into(),
            })?;
            model.predict_batch(
                &images,
                Options {
                    reading_order,
                    merge_fragments,
                },
            )
        })
        .map(|rows| rows.into_iter().map(ImagePrediction).collect())
        .map_err(|e| python_error(py, e))
    }
}

#[pymethods]
impl ImagePrediction {
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        self.0.to_json().map_err(|e| python_error(py, e))
    }
    fn to_text(&self) -> String {
        self.0.to_text()
    }
    fn to_html(&self, py: Python<'_>) -> PyResult<String> {
        self.0.to_html().map_err(|e| python_error(py, e))
    }
    #[pyo3(signature=(png,mode=None,show_order=None,show_score=None))]
    fn vis(
        &self,
        py: Python<'_>,
        png: &[u8],
        mode: Option<&str>,
        show_order: Option<bool>,
        show_score: Option<bool>,
    ) -> PyResult<String> {
        self.0
            .vis_with(
                png,
                rapiddoc::models::PreviewOptions {
                    mode,
                    show_order,
                    show_score,
                },
            )
            .map_err(|e| python_error(py, e))
    }
}
