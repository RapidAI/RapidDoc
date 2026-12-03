//! Original BatchAnalyze whole-page orientation and final poly restoration.
use super::*;
use image::{codecs::png::PngEncoder, imageops, ExtendedColorType, ImageEncoder, RgbImage};
use rapiddoc_pdf::render::RenderedPage;

pub(super) fn rotate(
    page: &rapiddoc_pdf::render::RenderedPage,
    label: &str,
) -> Result<rapiddoc_pdf::render::RenderedPage, Error> {
    let rotated = crate::processing::table_direction::image(&page.png, label, false)?;
    Ok(rapiddoc_pdf::render::RenderedPage {
        width: rotated.metadata["width"]
            .as_u64()
            .ok_or_else(|| error("Invalid rotated width"))? as u32,
        height: rotated.metadata["height"]
            .as_u64()
            .ok_or_else(|| error("Invalid rotated height"))? as u32,
        png: rotated.png,
        scale: page.scale,
    })
}

pub(super) fn restore(
    model: &mut Value,
    label: &str,
    width: u32,
    height: u32,
) -> Result<(), Error> {
    for item in model["layout_dets"]
        .as_array_mut()
        .ok_or_else(|| error("Invalid oriented layout"))?
    {
        item["rotate_label"] = json!(label);
        if !matches!(label, "90" | "270") {
            continue;
        }
        let p = item["poly"]
            .as_array()
            .filter(|p| p.len() == 8)
            .ok_or_else(|| error("Invalid oriented polygon"))?;
        let n = |i: usize| {
            p[i].as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| error("Invalid oriented coordinate"))
        };
        let (xmin, ymin, xmax, ymax) = (n(0)?, n(1)?, n(4)?, n(5)?);
        let [x0, y0, x1, y1] = if label == "90" {
            [
                width as f64 - 1. - ymax,
                xmin,
                width as f64 - 1. - ymin,
                xmax,
            ]
        } else {
            [
                ymin,
                height as f64 - 1. - xmax,
                ymax,
                height as f64 - 1. - xmin,
            ]
        };
        item["poly"] = json!([x0, y0, x1, y0, x1, y1, x0, y1]);
    }
    Ok(())
}

pub(super) fn rotate_quarters(
    page: &RenderedPage,
    rgb: &[u8],
    turns: u8,
) -> Result<(RenderedPage, RgbImage), Error> {
    let pixels = RgbImage::from_raw(page.width, page.height, rgb.to_vec())
        .ok_or_else(|| error("Invalid layout pixels"))?;
    let pixels = match turns {
        1 => imageops::rotate270(&pixels),
        2 => imageops::rotate180(&pixels),
        3 => imageops::rotate90(&pixels),
        _ => return Err(error("Invalid layout rotation")),
    };
    let (width, height) = pixels.dimensions();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(pixels.as_raw(), width, height, ExtendedColorType::Rgb8)
        .map_err(error)?;
    Ok((
        RenderedPage {
            width,
            height,
            png,
            scale: page.scale,
        },
        pixels,
    ))
}

pub(super) fn restore_page(page: &mut Value, size: [i64; 2], turns: u8) {
    let [width, height] = size.map(|n| n as f64);
    let point = |x: f64, y: f64| match turns {
        1 => [width - y, x],
        2 => [width - x, height - y],
        3 => [y, height - x],
        _ => [x, y],
    };
    restore_nodes(page, &point);
    page["page_size"] = json!(size);
}

fn restore_nodes(node: &mut Value, point: &impl Fn(f64, f64) -> [f64; 2]) {
    match node {
        Value::Array(children) => {
            for child in children {
                restore_nodes(child, point);
            }
        }
        Value::Object(fields) => {
            for key in ["bbox", "bbox_fs"] {
                if let Some(rect) = fields.get_mut(key) {
                    if let Some([x0, y0, x1, y1]) = (|| {
                        (rect.as_array()?.len() == 4).then_some(())?;
                        Some([
                            rect[0].as_f64()?,
                            rect[1].as_f64()?,
                            rect[2].as_f64()?,
                            rect[3].as_f64()?,
                        ])
                    })() {
                        let [x0, y0] = point(x0, y0);
                        let [x1, y1] = point(x1, y1);
                        *rect = json!([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
                    }
                }
            }
            if let Some(vertices) = fields
                .get_mut("polygon_points")
                .and_then(Value::as_array_mut)
            {
                for vertex in vertices {
                    if let (Some(x), Some(y)) = (vertex[0].as_f64(), vertex[1].as_f64()) {
                        *vertex = json!(point(x, y));
                    }
                }
            }
            for child in fields.values_mut() {
                restore_nodes(child, point);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restores_upright_boxes_and_quads_to_source_coordinates() {
        for (turns, bbox, quad) in [
            (1, json!([72., 12., 96., 43.]), json!([[96., 12.]])),
            (2, json!([57., 32., 88., 56.]), json!([[88., 56.]])),
            (3, json!([4., 17., 28., 48.]), json!([[4., 48.]])),
        ] {
            let mut page = json!({"page_size":[60,100],"para_blocks":[{"lines":[{"bbox":[12,4,43,28],"bbox_fs":[12,4,43,28],"polygon_points":[[12,4]]}]}]});
            restore_page(&mut page, [100, 60], turns);
            let line = &page["para_blocks"][0]["lines"][0];
            assert_eq!(page["page_size"], json!([100, 60]));
            assert_eq!(line["bbox"], bbox);
            assert_eq!(line["bbox_fs"], bbox);
            assert_eq!(line["polygon_points"], quad);
        }
    }
    #[test]
    fn original_restoration_including_unrotated_180_label() {
        for (label, expected) in [
            ("90", json!([69., 10., 79., 10., 79., 40., 69., 40.])),
            ("270", json!([20., 159., 30., 159., 30., 189., 20., 189.])),
            ("180", json!([10., 20., 40., 20., 40., 30., 10., 30.])),
        ] {
            let mut m = json!({"layout_dets":[{"poly":[10.,20.,40.,20.,40.,30.,10.,30.],"bbox":[10.,20.,40.,30.]}]});
            restore(&mut m, label, 100, 200).unwrap();
            assert_eq!(m["layout_dets"][0]["poly"], expected);
            assert_eq!(m["layout_dets"][0]["rotate_label"], label);
            assert_eq!(m["layout_dets"][0]["bbox"], json!([10., 20., 40., 30.]));
        }
    }
}
