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

pub(super) enum PageRestore {
    QuarterTurns(u8),
    Homography {
        matrix: rapiddoc_inference::layout_rectify::Mat3,
        orig_scale: f64,
        rect_scale: f64,
    },
}

pub(super) fn encode_rectified_page(
    rgb: &[u8],
    width: usize,
    height: usize,
    scale: f64,
) -> Result<RenderedPage, Error> {
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(rgb, width as u32, height as u32, ExtendedColorType::Rgb8)
        .map_err(error)?;
    Ok(RenderedPage {
        width: width as u32,
        height: height as u32,
        png,
        scale,
    })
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

pub(super) fn restore_page_with(page: &mut Value, size: [i64; 2], restore: &PageRestore) {
    match *restore {
        PageRestore::QuarterTurns(turns) => restore_page(page, size, turns),
        PageRestore::Homography {
            matrix,
            orig_scale,
            rect_scale,
        } => {
            use rapiddoc_inference::layout_rectify::{mat3_inv, mat3_mul};
            let Some(inv_px) = mat3_inv(matrix) else {
                page["page_size"] = json!(size);
                return;
            };
            let to_rect_px = [[rect_scale, 0.0, 0.0], [0.0, rect_scale, 0.0], [0.0, 0.0, 1.0]];
            let from_orig_px = [
                [1.0 / orig_scale, 0.0, 0.0],
                [0.0, 1.0 / orig_scale, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let inv_page = mat3_mul(from_orig_px, mat3_mul(inv_px, to_rect_px));
            let [width, height] = size.map(|n| n as f64);
            let point = |x: f64, y: f64| {
                let d = inv_page[2][0] * x + inv_page[2][1] * y + inv_page[2][2];
                let d = if d.abs() > 1e-9 { d } else { 1.0 };
                let rx = ((inv_page[0][0] * x + inv_page[0][1] * y + inv_page[0][2]) / d)
                    .clamp(0.0, width);
                let ry = ((inv_page[1][0] * x + inv_page[1][1] * y + inv_page[1][2]) / d)
                    .clamp(0.0, height);
                [rx, ry]
            };
            restore_nodes_quad(page, &point);
            page["page_size"] = json!(size);
        }
    }
}

fn restore_nodes_quad(node: &mut Value, point: &impl Fn(f64, f64) -> [f64; 2]) {
    match node {
        Value::Array(children) => {
            for child in children {
                restore_nodes_quad(child, point);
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
                        let corners = [
                            point(x0, y0),
                            point(x1, y0),
                            point(x1, y1),
                            point(x0, y1),
                        ];
                        let min_x = corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                        let min_y = corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                        let max_x = corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                        let max_y = corners.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                        *rect = json!([min_x, min_y, max_x, max_y]);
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
                restore_nodes_quad(child, point);
            }
        }
        _ => {}
    }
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
    #[test]
    fn restores_homography_rectified_boxes_and_quads_roundtrip() {
        use rapiddoc_inference::layout_rectify::{
            build_page_homography, transform_point_projective,
        };
        let orig_scale = 2.0;
        let rect_scale = 2.0;
        let matrix = build_page_homography(400, 600, &[6.0, 0.96, 0.0, 0.0, 0.0], 0.3, 0.3, 0.005)
            .expect("valid skew homography");
        let orig_pt = [120.0, 180.0];
        let orig_px = [orig_pt[0] * orig_scale, orig_pt[1] * orig_scale];
        let rect_px = transform_point_projective(orig_px, matrix).unwrap();
        let rect_pt = [rect_px[0] / rect_scale, rect_px[1] / rect_scale];
        let mut page = json!({
            "page_size": [220, 320],
            "para_blocks": [{
                "lines": [{
                    "bbox": [rect_pt[0] - 5.0, rect_pt[1] - 4.0, rect_pt[0] + 5.0, rect_pt[1] + 4.0],
                    "bbox_fs": [rect_pt[0] - 5.0, rect_pt[1] - 4.0, rect_pt[0] + 5.0, rect_pt[1] + 4.0],
                    "polygon_points": [rect_pt]
                }]
            }]
        });
        restore_page_with(
            &mut page,
            [200, 300],
            &PageRestore::Homography {
                matrix,
                orig_scale,
                rect_scale,
            },
        );
        assert_eq!(page["page_size"], json!([200, 300]));
        let restored = &page["para_blocks"][0]["lines"][0]["polygon_points"][0];
        let rx = restored[0].as_f64().unwrap();
        let ry = restored[1].as_f64().unwrap();
        assert!((rx - orig_pt[0]).abs() < 1e-4, "rx={rx} orig={orig_pt:?}");
        assert!((ry - orig_pt[1]).abs() < 1e-4, "ry={ry} orig={orig_pt:?}");
    }
    #[test]
    fn v4_page_rectification_defaults_on_without_external_orientation_model() {
        let req = Request::default();
        assert!(req.page_rectification);
        assert!(!req.doc_orientation_classify);
        assert!(req.uses_layout_orientation());

        let disabled = Request {
            page_rectification: false,
            ..Default::default()
        };
        assert!(!disabled.uses_layout_orientation());

        let non_v4 = Request {
            layout_model_type: "pp_doclayoutv3".into(),
            ..Default::default()
        };
        assert!(!non_v4.uses_layout_orientation());
    }
}
