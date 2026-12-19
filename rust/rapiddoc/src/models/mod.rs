//! Standalone PNG inference. Reuses the document model plan, cache and device policy.
use crate::sdk::{Config, Resources, Resource};
use rapiddoc_core::{Error, ErrorCode};
use rapiddoc_inference::{
    registry::Models, detection, recognition_batch, seal, table_match, table_structure,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Layout,
    Ocr,
    Table,
    Formula,
    Seal,
    Orientation,
}

pub struct ImageModel {
    task: Task,
    models: Models,
    geos: Option<PathBuf>,
    layout_v4: bool,
    threshold: f32,
    shape: String,
}

fn invalid(msg: impl ToString) -> Error {
    Error {
        code: ErrorCode::InvalidInput,
        message: msg.to_string(),
    }
}

#[derive(Debug, Serialize)]
pub struct ModelResult {
    pub task: Task,
    #[serde(flatten)]
    pub data: Value,
}

#[derive(Clone, Copy)]
pub struct Options {
    pub reading_order: bool,
    pub merge_fragments: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            reading_order: true,
            merge_fragments: false,
        }
    }
}
impl ImageModel {
    pub fn new(task: Task, mut config: Config, resources: Resources) -> Result<Self, Error> {
        if task == Task::Table && config.table_config.get("model_type").is_none() {
            config = config.table_model("slanet_plus");
        }
        let plan = config.model_plan()?;
        let roles: &[&str] = match task {
            Task::Layout => &["layout_model"],
            Task::Ocr => &["detector", "recognizer"],
            Task::Table => {
                if plan.table_variant != "slanet-plus" {
                    return Err(invalid("Standalone table inference requires slanet_plus"));
                }
                &["table_model", "detector", "recognizer"]
            }
            Task::Seal => &["seal_detector", "seal_recognizer"],
            Task::Orientation => &["orientation"],
            Task::Formula => &["formula_model"],
        };
        let layout = config.layout_config["model_type"]
            .as_str()
            .unwrap_or("pp_doclayoutv4");
        if task == Task::Layout && !matches!(layout, "pp_doclayoutv4" | "pp_doclayoutv3") {
            return Err(invalid("Expected pp_doclayoutv3 or pp_doclayoutv4"));
        }
        let layout_v4 = layout == "pp_doclayoutv4";
        let threshold = config.layout_config["conf_thresh"]
            .as_f64()
            .unwrap_or(if layout_v4 { 0.3 } else { 0.5 }) as f32;
        if task == Task::Layout && !(0.0..=1.0).contains(&threshold) {
            return Err(invalid("conf_thresh must be in [0,1]"));
        }
        let geos = if task == Task::Seal || (task == Task::Layout && layout_v4) {
            Some(resources.locate(Resource::Geos)?)
        } else {
            None
        };
        let mut descriptors = std::collections::BTreeMap::new();
        for &name in roles {
            let (descriptor, _) = plan.models[name].resolve(&resources)?;
            descriptors.insert(name.to_owned(), descriptor);
        }
        Ok(Self {
            task,
            models: Models::new(descriptors),
            geos,
            layout_v4,
            threshold,
            shape: plan.layout_shape,
        })
    }

    pub fn predict_batch(
        &mut self,
        images: &[Vec<u8>],
        options: Options,
    ) -> Result<Vec<ModelResult>, Error> {
        if images.is_empty() {
            return Ok(vec![]);
        }
        if self.task == Task::Formula {
            let rows = self.models.with("formula_model", |m| {
                m.recognize_formula_batch_png(images, 1)
            })?;
            if rows.len() != images.len() {
                return Err(invalid("Unexpected formula count"));
            }
            return Ok(rows
                .into_iter()
                .map(|latex| ModelResult {
                    task: self.task,
                    data: json!({"latex":latex}),
                })
                .collect());
        }
        images
            .iter()
            .map(|image| self.predict_png(image, options))
            .collect()
    }

    pub fn predict_png(&mut self, png: &[u8], options: Options) -> Result<ModelResult, Error> {
        let data = match self.task {
            Task::Layout => {
                let rows = self.models.with("layout_model", |m| {
                    if self.layout_v4 {
                        m.layout_v4_png(png, self.threshold, &self.shape, self.geos.as_deref())
                    } else {
                        Ok(m.layout_png(png, self.threshold)?
                            .into_iter()
                            .map(|r| json!(r))
                            .collect())
                    }
                })?;
                let column = |key: &str| rows.iter().map(|r| &r[key]).collect::<Vec<_>>();
                json!({"boxes":column("coordinate"),"polygon_points":column("polygon_points"),
                    "class_names":column("label"),"scores":column("score"),"orders":column("order")})
            }
            Task::Orientation => {
                let o = self
                    .models
                    .with("orientation", |m| m.classify_orientation_png(png))?;
                json!({"angle":o.rotation_degrees,"score":o.score,"margin":o.margin})
            }
            Task::Formula => {
                use rapiddoc_inference::formula::{FormulaImage, FormulaTimings};
                let mut formulas = self.models.with("formula_model", |model| {
                    model.recognize_formula_images(
                        &[FormulaImage::Png(png)],
                        1,
                        &mut FormulaTimings::default(),
                    )
                })?;
                let latex = formulas.pop().ok_or_else(|| invalid("No formula"))?;
                json!({"latex":latex})
            }
            Task::Seal => self.seal(png)?,
            Task::Ocr | Task::Table => self.ocr(png, options)?,
        };
        Ok(ModelResult {
            task: self.task,
            data,
        })
    }

    fn seal(&mut self, png: &[u8]) -> Result<Value, Error> {
        let (bgr, w, h) = rapiddoc_inference::preprocess::decode_png(png, 16_000_000)?;
        let boxes = self
            .models
            .with("seal_detector", |m| m.detect_seal_bgr(&bgr, w, h))?;
        let cropper = seal::Cropper::load(
            self.geos
                .as_deref()
                .ok_or_else(|| invalid("Missing GEOS"))?,
        )?;
        let mut polygons = Vec::new();
        let mut texts = Vec::new();
        let mut scores = Vec::new();
        for group in boxes.chunks(6) {
            let images = group
                .iter()
                .map(|b| {
                    let crop = cropper.crop(&bgr, w, h, &b.points)?;
                    Ok(recognition_batch::Image {
                        bgr: crop.bgr,
                        width: crop.width,
                        height: crop.height,
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let rec = self
                .models
                .with("seal_recognizer", |m| m.recognize_images(&images, 6))?;
            if rec.len() != group.len() {
                return Err(invalid("Unexpected seal count"));
            }
            for (b, r) in group.iter().zip(rec) {
                if r.confidence >= 0.5 {
                    polygons.push(&b.points);
                    texts.push(r.text);
                    scores.push(r.confidence);
                }
            }
        }
        Ok(json!({"boxes":polygons,"txts":texts,"scores":scores,"text":texts.join("\n")}))
    }

    fn ocr(&mut self, png: &[u8], options: Options) -> Result<Value, Error> {
        let mut boxes = self.models.with("detector", |m| m.detect_png(png))?;
        detection::sort_reading_order(&mut boxes);
        let points = boxes.iter().map(|b| b.points).collect::<Vec<_>>();
        let rec = if points.is_empty() {
            vec![]
        } else {
            self.models
                .with("recognizer", |m| m.recognize_regions_png(png, &points))?
        };
        if rec.len() != points.len() {
            return Err(invalid("Unexpected OCR count"));
        }
        let bounds = if self.task == Task::Table || options.reading_order || options.merge_fragments
        {
            points
                .iter()
                .map(|p| {
                    table_match::bounds(&std::array::from_fn::<_, 8, _>(|i| {
                        f64::from(p[i / 2][i % 2])
                    }))
                })
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            Vec::new()
        };
        if self.task == Task::Table {
            let s = self.models.with("table_model", |m| {
                m.table_structure_png(png, table_structure::Variant::SlanetPlus)
            })?;
            let cells = s
                .cell_bboxes
                .iter()
                .map(|b| b.iter().copied().map(f64::from).collect())
                .collect::<Vec<_>>();
            let rects = bounds.iter().map(|a| a.to_vec()).collect::<Vec<_>>();
            let matches = table_match::match_cells(&cells, &rects)?;
            let texts = matches
                .cells
                .iter()
                .map(|ids| {
                    ids.iter()
                        .map(|&i| rec[i].text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect::<Vec<_>>();
            let html = rapiddoc_render::structure::html(&s.tokens, &texts)?;
            let tags = s.tokens.iter().map(String::as_str).collect::<Vec<_>>();
            let logic =
                crate::processing::table_match::logic(&tags, &mut crate::legacy_page::Work(0))?;
            return Ok(
                json!({"html":html,"cell_bboxes":s.cell_bboxes,"cell_texts":texts,"logic_points":logic,"score":s.confidence}),
            );
        }
        let order = if options.reading_order {
            xycut_plus::order(&bounds)
        } else {
            (0..points.len()).collect()
        };
        let txts = order
            .iter()
            .map(|&i| rec[i].text.as_str())
            .collect::<Vec<_>>();
        let text = if options.merge_fragments {
            join_lines(&txts, order.iter().map(|&i| bounds[i]))
        } else {
            txts.join("\n")
        };
        Ok(json!({"orders":order,"text":text,"txts":txts,
            "scores":order.iter().map(|&i|rec[i].confidence).collect::<Vec<_>>(),
            "boxes":order.iter().map(|&i|points[i]).collect::<Vec<_>>() }))
    }
}

fn join_lines(texts: &[&str], boxes: impl Iterator<Item = [f64; 4]>) -> String {
    let mut lines = Vec::<String>::new();
    let mut prev: Option<[f64; 4]> = None;
    for (&text, [x, y, r, b]) in texts.iter().zip(boxes) {
        if text.is_empty() {
            continue;
        }
        if let (Some([px, py, pr, pb]), Some(last)) = (prev, lines.last_mut()) {
            let h = (b - y).min(pb - py);
            let gap = x.max(px) - r.min(pr);
            let (top, end) = (y.max(py), b.min(pb));
            if h > 0. && end - top >= 0.8 * h && (0.0..=h).contains(&gap) {
                let (a, c) = if x < px {
                    (text, last.as_str())
                } else {
                    (last.as_str(), text)
                };
                let space = if a.as_bytes().last().is_some_and(u8::is_ascii_alphanumeric)
                    && c.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
                {
                    " "
                } else {
                    ""
                };
                *last = format!("{a}{space}{c}");
                prev = Some([x.min(px), top, r.max(pr), end]);
                continue;
            }
        }
        lines.push(text.to_owned());
        prev = Some([x, y, r, b]);
    }
    lines.join("\n")
}

mod export;
pub use export::PreviewOptions;
mod xycut_plus;
