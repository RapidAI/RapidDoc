use super::*;
use std::fmt::Write;

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[derive(Default)]
pub struct PreviewOptions<'a> {
    pub mode: Option<&'a str>,
    pub show_order: Option<bool>,
    pub show_score: Option<bool>,
}

impl ModelResult {
    pub fn to_html(&self) -> Result<String, Error> {
        if self.task != Task::Table {
            return Err(invalid("HTML export requires a table"));
        }
        Ok(format!(
            r#"<!doctype html><html><head><meta charset="UTF-8"><style>
body{{font:16px system-ui,sans-serif;margin:24px;color:#183047}}
table{{border-collapse:collapse;min-width:50%}}th,td{{border:1px solid #8da4b7;text-align:center;padding:8px 14px}}
th,tr:first-child{{background:#e4eff9;font-weight:600}}tr:nth-child(even){{background:#f5f9fc}}
</style></head><body>{}</body></html>"#,
            self.to_text()
        ))
    }

    pub fn to_json(&self) -> Result<String, Error> {
        serde_json::to_string(self).map_err(invalid)
    }

    pub fn to_text(&self) -> String {
        let key = match self.task {
            Task::Formula => "latex",
            Task::Orientation => return self.data["angle"].to_string(),
            Task::Table => "html",
            Task::Layout => {
                return self.data["class_names"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("\n")
            }
            _ => "text",
        };
        self.data[key].as_str().unwrap_or_default().to_owned()
    }

    /// Self-contained SVG with the source image, geometry and escaped labels.
    pub fn vis(&self, png: &[u8]) -> Result<String, Error> {
        self.vis_with(png, PreviewOptions::default())
    }

    pub fn vis_with(&self, png: &[u8], options: PreviewOptions<'_>) -> Result<String, Error> {
        let mode = options.mode.unwrap_or(match self.task {
            Task::Ocr => "layout",
            Task::Table => "cells",
            _ => "list",
        });
        if !matches!(
            (self.task, mode),
            (_, "list") | (Task::Ocr, "layout") | (Task::Table, "logic" | "cells")
        ) {
            return Err(invalid("Invalid preview mode for this task"));
        }
        let show_order = options.show_order.unwrap_or(mode != "cells");
        let show_score = options.show_score.unwrap_or(mode == "list");
        let (w, h) =
            image::ImageReader::with_format(std::io::Cursor::new(png), image::ImageFormat::Png)
                .into_dimensions()
                .map_err(invalid)?;
        let d = &self.data;
        let boxes = if self.task == Task::Table {
            &d["cell_bboxes"]
        } else {
            &d["boxes"]
        };
        let names = match self.task {
            Task::Layout => "class_names",
            Task::Table => "cell_texts",
            _ => "txts",
        };
        let mut geometry = String::new();
        let mut labels = Vec::new();
        for (i, b) in boxes.as_array().into_iter().flatten().enumerate() {
            let poly = &d["polygon_points"][i];
            let shape = if poly.is_array() { poly } else { b };
            let coords = shape.as_array().ok_or_else(|| invalid("Expected box"))?;
            let mut xy = Vec::new();
            for item in coords {
                if let Some(pair) = item.as_array() {
                    xy.extend(pair.iter().filter_map(Value::as_f64));
                } else if let Some(n) = item.as_f64() {
                    xy.push(n);
                }
            }
            if xy.len() == 4 {
                xy = vec![xy[0], xy[1], xy[2], xy[1], xy[2], xy[3], xy[0], xy[3]];
            }
            if xy.len() < 6 || xy.len() % 2 != 0 {
                continue;
            }
            let mut points = String::new();
            for p in xy.chunks_exact(2) {
                write!(points, "{},{} ", p[0], p[1]).unwrap();
            }
            let id = i + 1;
            let color = ["#1262a3", "#08735d", "#994408", "#714995"][i % 4];
            let score = d["scores"][i]
                .as_f64()
                .filter(|_| show_score)
                .map(|s| format!(" {s:.3}"))
                .unwrap_or_default();
            let name = if !show_order {
                String::new()
            } else if mode == "logic" {
                d["logic_points"]
                    .get(i)
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 4)
                    .map(|a| {
                        let span = |i: usize| {
                            if a[i] == a[i + 1] {
                                a[i].to_string()
                            } else {
                                format!("{}-{}", a[i], a[i + 1])
                            }
                        };
                        escape(&format!("R{} C{}", span(0), span(2)))
                    })
                    .unwrap_or_else(|| id.to_string())
            } else {
                id.to_string()
            };
            let text = d[names][i].as_str().unwrap_or("");
            write!(
                geometry,
                r#"<polygon points="{points}" fill="none" stroke="{color}" stroke-width="1.6"/>"#
            )
            .unwrap();
            if mode == "logic" && show_order {
                let x = (xy[0] + xy[4]) * 0.5;
                let y = (xy[1] + xy[5]) * 0.5;
                let size = ((xy[2] - xy[0]).abs() / (name.len() as f64 * 0.7))
                    .min((xy[5] - xy[1]).abs() * 0.65)
                    .clamp(1., 16.);
                write!(geometry,r#"<g transform="translate({w} 0)"><polygon points="{points}" fill="none" stroke="{color}"/><text x="{x}" y="{y}" text-anchor="middle" dominant-baseline="middle" font-size="{size}" fill="{color}">{name}</text></g>"#).unwrap();
            } else if mode != "cells" && (show_order || show_score) {
                let label = format!("{name}{score}");
                let len = label.len() * 8 + 4;
                let (x, y) = if mode == "layout" && xy[0] >= len as f64 {
                    (xy[0] - len as f64, (xy[1] + xy[7]) * 0.5 + 4.)
                } else {
                    (xy[0], (xy[1] - 1.).max(13.))
                };
                write!(geometry,r#"<rect x="{x}" y="{}" width="{len}" height="14" fill="{color}"/><text x="{}" y="{y}" font-size="12" fill="white">{label}</text>"#,y-12.,x+2.).unwrap();
            }
            if mode == "layout" {
                let angle = (xy[3] - xy[1]).atan2(xy[2] - xy[0]).to_degrees();
                let width = (xy[2] - xy[0]).hypot(xy[3] - xy[1]).max(1.);
                let height = (xy[7] - xy[1]).hypot(xy[6] - xy[0]).max(1.);
                let size = (height * 0.82).min(
                    width
                        / text
                            .chars()
                            .map(|c| if c.is_ascii() { 0.58 } else { 1. })
                            .sum::<f64>()
                            .max(1.),
                );
                write!(geometry,r#"<g transform="translate({w} 0)"><text transform="translate({} {}) rotate({angle})" x="1" y="{}" font-size="{size}" fill="{color}">{}</text></g>"#,xy[0],xy[1],height*0.5+size*0.35,escape(text)).unwrap();
            } else if mode == "list" {
                labels.push(format!("{name}{score}  {text}"));
            }
        }
        let mut width = if mode == "layout" || (mode == "logic" && show_order) {
            2 * u64::from(w)
        } else {
            u64::from(w)
        };
        let mut height = h as u64;
        if self.task == Task::Orientation {
            let angle = d["angle"].as_u64().unwrap_or_default();
            let (rw, rh) = if angle % 180 == 0 { (w, h) } else { (h, w) };
            write!(geometry,r##"<use href="#original" transform="translate({} {}) rotate(-{angle}) translate(-{} -{})"/>"##,w as f64+rw as f64/2.,rh as f64/2.,w as f64/2.,h as f64/2.).unwrap();
            width += rw as u64;
            height = height.max(rh as u64);
            labels.push(format!("{angle} degrees"));
        } else if self.task == Task::Formula {
            labels.push(self.to_text());
        }
        for line in labels {
            height += 24;
            width = width.max(18 * line.chars().count() as u64 + 16);
            write!(
                geometry,
                r#"<text x="6" y="{height}">{}</text>"#,
                escape(&line)
            )
            .unwrap();
        }
        Ok(format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{}" font-size="16"><rect width="100%" height="100%" fill="white"/><image id="original" width="{w}" height="{h}" href="data:image/png;base64,{}"/>{geometry}</svg>"#,
            height + 8,
            base64::encode(png)
        ))
    }
}

#[test]
fn text_and_svg_preserve_ocr_content() {
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(20, 20)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let result = ModelResult {
        task: Task::Ocr,
        data: json!({"text":"<&","txts":["<&"],"boxes":[[1,1,10,10]]}),
    };
    assert_eq!(result.to_text(), "<&");
    let preview = result.vis(png.get_ref()).unwrap();
    assert!(preview.contains("&lt;&amp;"));
    assert_eq!(preview.matches("<polygon").count(), 1);
    let table = ModelResult {
        task: Task::Table,
        data: json!({"cell_bboxes":[[1,1,18,18]],"logic_points":[[0,0,0,0]],"html":"<table></table>"}),
    };
    let cells = table.vis(png.get_ref()).unwrap();
    assert!(cells.contains("<polygon"));
    assert!(!cells.contains("<text"));
    let grid = table
        .vis_with(
            png.get_ref(),
            PreviewOptions {
                mode: Some("logic"),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(grid.contains("R0 C0"));
    assert!(result.to_json().unwrap().contains("ocr"));
    assert_eq!(
        join_lines(
            &["B", "A", "C"],
            [[11., 0., 20., 10.], [0., 0., 10., 10.], [0., 12., 10., 22.]].into_iter()
        ),
        "A B\nC"
    );
}
