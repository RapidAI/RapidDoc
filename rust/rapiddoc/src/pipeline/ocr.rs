//! Original formula -> native OCR plan -> detection -> cross-page recognition order.
use super::*;

fn can_keep_native(
    pages: &Value,
    targets: &[crate::legacy_post_ocr::Target],
    error: &Error,
) -> bool {
    matches!(
        error.code,
        ErrorCode::ModelMissing | ErrorCode::DeviceUnavailable | ErrorCode::RuntimeUnavailable
    ) && targets.iter().all(|target| {
        pages.pointer(&target.path).is_some_and(|span| {
            span["_repair_native"] == true
                && span["content"]
                    .as_str()
                    .is_some_and(|s| !s.trim().is_empty())
        })
    })
}

/// Python groups detector regions over the entire page window, then collects
/// recognition crops page by page. Equal-aspect crops must enter NumPy's sort
/// in that same order: changing their padded batch neighbours changes logits.
fn order_body_groups(plans: &mut [(&mut Value, usize)]) -> Result<(), Error> {
    let mut groups = Vec::<Value>::new();
    for (plan, _) in plans.iter() {
        let mut jobs = array(&plan["detect"])?.iter().collect::<Vec<_>>();
        jobs.sort_by_key(|j| j["layout_index"].as_u64());
        for job in jobs {
            let shape = &job["target_shape"];
            if !groups.contains(shape) {
                groups.push(shape.clone());
            }
        }
    }
    for (plan, prefix) in plans {
        let mut ranks = Vec::new();
        for job in array(&plan["detect"])? {
            let index = job["layout_index"]
                .as_u64()
                .ok_or_else(|| error("Invalid detector layout index"))?
                as usize;
            let order = plan["model"]["layout_dets"][index]["original_order"].clone();
            let rank = groups
                .iter()
                .position(|g| g == &job["target_shape"])
                .unwrap();
            ranks.push((order, rank));
        }
        let dets = plan["model"]["layout_dets"]
            .as_array_mut()
            .ok_or_else(|| error("Invalid OCR model"))?;
        dets[*prefix..].sort_by_key(|span| {
            ranks
                .iter()
                .find(|(order, _)| order == &span["original_order"])
                .map(|(_, rank)| *rank)
        });
        let recognition = dets
            .iter()
            .enumerate()
            .filter_map(|(index, span)| {
                span.get("np_img")
                    .map(|source| json!({"source":source,"model_index":index}))
            })
            .collect::<Vec<_>>();
        plan["recognition"] = Value::Array(recognition);
    }
    Ok(())
}

#[cfg(test)]
mod grouping_tests {
    use super::*;
    #[test]
    fn global_resolution_order_includes_jobs_without_recognition() {
        let mut first = json!({"detect":[{"layout_index":0,"target_shape":[64,128]}],
            "model":{"layout_dets":[{"original_order":0}]},"recognition":[]});
        let mut second = json!({"detect":[{"layout_index":0,"target_shape":[128,64]},{"layout_index":1,"target_shape":[64,128]}],
            "model":{"layout_dets":[{"original_order":0},{"original_order":1},
                {"original_order":0,"np_img":"a"},{"original_order":0,"np_img":"b"},
                {"original_order":1,"np_img":"c"}]}});
        order_body_groups(&mut [(&mut first, 1), (&mut second, 2)]).unwrap();
        assert_eq!(first["recognition"], json!([]));
        assert_eq!(
            second["recognition"],
            json!([{"source":"c","model_index":2},{"source":"a","model_index":3},{"source":"b","model_index":4}])
        );
        assert_eq!(
            second["model"]["layout_dets"][0],
            json!({"original_order":0})
        );
    }
}
fn formula_job_bbox_pt(page: &Page, layout_index: usize) -> Option<[f64; 4]> {
    let det = page.plan["model"]["layout_dets"].get(layout_index)?;
    let (px0, py0, px1, py1) = if let Some(poly) = det["poly"].as_array().filter(|p| p.len() >= 8) {
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for pair in poly.chunks_exact(2) {
            let x = pair[0].as_f64()?;
            let y = pair[1].as_f64()?;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        (x0, y0, x1, y1)
    } else {
        let crop = page.plan["formulas"]
            .as_array()?
            .iter()
            .find(|c| c["layout_index"].as_u64() == Some(layout_index as u64))?;
        let useful = crop["useful_list"].as_array()?;
        if useful.len() < 6 {
            return None;
        }
        (
            useful[2].as_f64()?,
            useful[3].as_f64()?,
            useful[4].as_f64()?,
            useful[5].as_f64()?,
        )
    };

    let (sx, sy) = if let Some(size) = page.facts["size"].as_array().filter(|s| s.len() >= 2) {
        let pw = size[0].as_f64().unwrap_or(0.0);
        let ph = size[1].as_f64().unwrap_or(0.0);
        if pw > 0.0 && ph > 0.0 && page.image.width > 0 && page.image.height > 0 {
            (page.image.width as f64 / pw, page.image.height as f64 / ph)
        } else if page.image.scale > 0.0 {
            (page.image.scale, page.image.scale)
        } else {
            return None;
        }
    } else if page.image.scale > 0.0 {
        (page.image.scale, page.image.scale)
    } else {
        return None;
    };

    if sx <= 0.0 || sy <= 0.0 {
        return None;
    }
    let bbox = [px0 / sx, py0 / sy, px1 / sx, py1 / sy];
    if !bbox.iter().all(|v| v.is_finite()) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return None;
    }
    Some(bbox)
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn formulas(
        &mut self,
        pages: &mut [Page],
        library: &Path,
        data: &[u8],
        r: &Request,
        batch_size: usize,
        retry_clipped_inline: bool,
        resolve: &mut Resolver<'_>,
        timings: &mut Timings,
        progress: &mut dyn FnMut(usize, usize, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let prepared = std::time::Instant::now();
        let jobs = op(
            "plan_model_formulas",
            json!({"plans": pages.iter().map(|p| &p.plan).collect::<Vec<_>>()}),
        )?;
        let job_list = array(&jobs["jobs"])?;
        let total_jobs = job_list.len();
        let mut restored_bounds = Vec::new();
        let mut resolved_latex: Vec<Option<String>> = vec![None; total_jobs];
        let mut pdf_resolved = 0usize;
        let preparation = prepared.elapsed();

        if r.formula_pdf_fastpath && total_jobs > 0 && data.starts_with(b"%PDF-") {
            let pdf_started = std::time::Instant::now();
            let mut by_page: BTreeMap<usize, Vec<(usize, [f64; 4])>> = BTreeMap::new();
            for (job_idx, job) in job_list.iter().enumerate() {
                let key = job["source"]
                    .as_str()
                    .ok_or_else(|| error("Invalid formula source"))?;
                let local_page = job["page"].as_u64().unwrap() as usize;
                let layout_index = job["layout_index"].as_u64().unwrap() as usize;
                let page = &pages[local_page];
                if !page.native_text
                    || page.layout_rotated
                    || matches!(page.orientation_label.as_deref(), Some("90" | "180" | "270"))
                    || page.facts["rotation"].as_i64().unwrap_or(0) != 0
                    || page.formula_numbers.contains_key(key)
                    || page.formula_rotated.contains(key)
                {
                    continue;
                }
                if let Some(bbox_pt) = formula_job_bbox_pt(page, layout_index) {
                    by_page.entry(page.index).or_default().push((job_idx, bbox_pt));
                }
            }

            if !by_page.is_empty() {
                let mut page_requests = Vec::with_capacity(by_page.len());
                let mut page_job_indices = Vec::with_capacity(by_page.len());
                for (source_page_idx, items) in by_page {
                    let (j_idxs, bboxes): (Vec<_>, Vec<_>) = items.into_iter().unzip();
                    page_requests.push((source_page_idx, bboxes));
                    page_job_indices.push(j_idxs);
                }

                let extracted = rapiddoc_pdf::formula_primitives::extract_document_regions(
                    library,
                    data,
                    &page_requests,
                    !r.formula_pdf_only,
                    rapiddoc_inference::formula::pdf_formula::DEFAULT_PAD_PT,
                    24,
                    None,
                    &Limits::default(),
                );
                if let Ok(page_regions) = extracted {
                    let mut candidates = Vec::new();
                    for (j_idxs, pr) in page_job_indices.iter().zip(page_regions.iter()) {
                        for (&job_idx, region) in j_idxs.iter().zip(pr.regions.iter()) {
                            if region.skip_reason.is_none() {
                                candidates.push((job_idx, region));
                            }
                        }
                    }
                    if !candidates.is_empty() {
                        let pdf_res = self.models.with_lazy("formula_pdf_model", resolve, |model| {
                            let infer_started = std::time::Instant::now();
                            for (job_idx, region) in &candidates {
                                let nodes: Vec<rapiddoc_inference::formula::pdf_formula::PdfFormulaNode> =
                                    region
                                        .nodes
                                        .iter()
                                        .map(|nd| rapiddoc_inference::formula::pdf_formula::PdfFormulaNode {
                                            ch: nd.ch.clone(),
                                            font: nd.font.clone(),
                                            size: nd.size,
                                            flags: nd.flags,
                                            bbox: nd.bbox,
                                            is_rule: nd.is_rule,
                                        })
                                        .collect();
                                let pred = model.recognize_pdf_formula_with_policy(
                                    &nodes,
                                    &region.bmps,
                                    region.bmp_size,
                                    rapiddoc_inference::formula::pdf_formula::DEFAULT_MIN_CONF,
                                    rapiddoc_inference::formula::pdf_formula::DEFAULT_MAX_NODES,
                                    !r.formula_pdf_only,
                                )?;
                                if pred.ok {
                                    resolved_latex[*job_idx] = Some(pred.latex);
                                    pdf_resolved += 1;
                                    progress(
                                        pdf_resolved,
                                        total_jobs,
                                        (preparation + infer_started.elapsed()).as_secs_f64(),
                                    )?;
                                }
                            }
                            Ok(())
                        });
                        match pdf_res {
                            Ok(()) => {}
                            Err(e)
                                if !r.formula_pdf_only
                                    && matches!(
                                        e.code,
                                        ErrorCode::ModelMissing
                                            | ErrorCode::RuntimeUnavailable
                                            | ErrorCode::DeviceUnavailable
                                    ) =>
                            {
                                // Offline/local-model runs without rapid_formula_pdf.onnx degrade to visual fallback.
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
            }
            timings.add("formula_pdf_fastpath", pdf_started, pdf_resolved);
        }

        let unresolved: Vec<usize> = resolved_latex
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_none().then_some(i))
            .collect();

        let mut phases = rapiddoc_inference::formula::FormulaTimings::default();
        if !unresolved.is_empty() && !r.formula_pdf_only {
            let mut images = Vec::with_capacity(unresolved.len());
            let mut numbers = Vec::with_capacity(unresolved.len());
            for &job_idx in &unresolved {
                let job = &job_list[job_idx];
                let key = job["source"]
                    .as_str()
                    .ok_or_else(|| error("Invalid formula source"))?;
                let page_index = job["page"].as_u64().unwrap() as usize;
                numbers.push(pages[page_index].formula_numbers.get(key));
                images.push(
                    pages
                        .iter()
                        .find_map(|page| {
                            page.formula_pixels
                                .get(key)
                                .map(rapiddoc_inference::formula::FormulaImage::Rgb)
                                .or_else(|| {
                                    page.images.get(key).map(|png| {
                                        rapiddoc_inference::formula::FormulaImage::Png(
                                            png.as_slice(),
                                        )
                                    })
                                })
                        })
                        .ok_or_else(|| error("Invalid formula source"))?,
                );
            }

            let vis_count = images.len();
            let vis_results = self.models.with_lazy("formula_model", resolve, |model| {
                let started = std::time::Instant::now();
                let mut results = model.recognize_formula_images_with_progress(
                    &images,
                    batch_size,
                    &mut phases,
                    &mut |done, _total| {
                        progress(
                            pdf_resolved + done,
                            total_jobs,
                            (preparation + started.elapsed()).as_secs_f64(),
                        )
                    },
                )?;
                if retry_clipped_inline {
                    use rapiddoc_inference::formula::FormulaImage;
                    for (&job_idx, result) in unresolved.iter().zip(&mut results) {
                        if !crate::region_flow::retry_inline(result) {
                            continue;
                        }
                        let job = &job_list[job_idx];
                        let page_index = job["page"].as_u64().unwrap() as usize;
                        let layout_index = job["layout_index"].as_u64().unwrap() as usize;
                        let page = &pages[page_index];
                        let dets = array(&page.plan["model"]["layout_dets"])?;
                        if dets[layout_index]["category_id"] != 13 {
                            continue;
                        }
                        let crop = array(&page.plan["formulas"])?
                            .iter()
                            .find(|crop| crop["layout_index"] == job["layout_index"])
                            .ok_or_else(|| error("Invalid formula crop"))?;
                        let useful = &crop["useful_list"];
                        let bounds = [2, 3, 4, 5].map(|i| useful[i].as_i64().unwrap_or(-1));
                        let Some((expanded, image)) =
                            crate::legacy_model::crops::clipped_inline_formula_retry(
                                dets,
                                layout_index,
                                bounds,
                                &page.image.png,
                            )?
                        else {
                            continue;
                        };
                        let candidate = model
                            .recognize_formula_images(
                                &[FormulaImage::Rgb(&image)],
                                1,
                                &mut phases,
                            )?
                            .pop()
                            .unwrap_or_default();
                        if crate::region_flow::usable_retry(&candidate) {
                            *result = candidate;
                            restored_bounds.push((page_index, layout_index, bounds, expanded));
                        }
                    }
                }
                let mut retry = vec![];
                for (i, (result, number)) in results.iter_mut().zip(numbers).enumerate() {
                    let Some((label, original)) = number else {
                        continue;
                    };
                    let body = result.trim();
                    let body = body.strip_prefix(r"\[").unwrap_or(body);
                    let body = body.strip_suffix(r"\]").unwrap_or(body).trim();
                    if body.is_empty() {
                        retry.push((i, rapiddoc_inference::formula::FormulaImage::Rgb(original)));
                    } else if !result.contains(r"\tag") {
                        *result = format!(r"{body}\tag{{{label}}}");
                    }
                }
                if !retry.is_empty() {
                    let (indices, originals): (Vec<_>, Vec<_>) = retry.into_iter().unzip();
                    let mut retry_timings = rapiddoc_inference::formula::FormulaTimings::default();
                    let retried = model.recognize_formula_images(
                        &originals,
                        batch_size,
                        &mut retry_timings,
                    )?;
                    phases.validation += retry_timings.validation;
                    phases.preprocessing += retry_timings.preprocessing;
                    phases.inference += retry_timings.inference;
                    phases.decoding += retry_timings.decoding;
                    for (i, result) in indices.into_iter().zip(retried) {
                        results[i] = result;
                    }
                }
                Ok(results)
            })?;
            for (stage, duration) in [
                ("formula_validation", phases.validation),
                ("formula_preprocessing", phases.preprocessing),
                ("formula_inference", phases.inference),
                ("formula_decoding", phases.decoding),
            ] {
                let entry = timings.0.entry(stage).or_default();
                entry.0 += duration;
                entry.1 += vis_count;
            }
            drop(images);
            for (job_idx, text) in unresolved.into_iter().zip(vis_results) {
                resolved_latex[job_idx] = Some(text);
            }
        } else if total_jobs > 0 && pdf_resolved < total_jobs {
            progress(total_jobs, total_jobs, prepared.elapsed().as_secs_f64())?;
        }

        let results: Vec<String> = resolved_latex
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect();
        let mut plans = Value::Array(pages.iter_mut().map(|p| p.plan.take()).collect());
        for (page, index, bounds, expanded) in restored_bounds {
            let det = &mut plans[page]["model"]["layout_dets"][index];
            let b = array(&det["bbox"])?;
            let [mut x0, y0, mut x1, y1] = [0, 1, 2, 3].map(|i| b[i].as_i64().unwrap());
            if expanded[0] < bounds[0] {
                x0 = expanded[0];
            } else {
                x1 = expanded[2];
            }
            det["bbox"] = json!([x0, y0, x1, y1]);
            det["poly"] = json!([x0, y0, x1, y0, x1, y1, x0, y1]);
            det.as_object_mut().unwrap().remove("polygon_points");
        }
        let mut request = json!({"plans":null,"results":results});
        request["plans"] = plans;
        let mut output = op("apply_model_formulas", request)?;
        let plans = output
            .as_array_mut()
            .ok_or_else(|| error("Invalid formula plan output"))?;
        if plans.len() != pages.len() {
            return Err(error("Invalid formula plan count"));
        }
        for (page, plan) in pages.iter_mut().zip(plans.drain(..)) {
            page.plan = plan;
        }
        Ok(())
    }
    pub(super) fn prepare_ocr(
        &mut self,
        page: &mut Page,
        r: &Request,
        resolve: &mut Resolver<'_>,
        timings: &mut Timings,
        memory: &mut RecognitionMemory,
    ) -> Result<(), Error> {
        let started = std::time::Instant::now();
        let native = crate::processing::native_ocr::plan_page(
            page.plan["model"].take(), &page.plan["ocr"], &page.facts, page.image.scale,
            page.flow.pending() == Some(Task::NativeText), &r.use_det_mode,
        )?;
        let sources = array(&native["detect"])?
            .iter()
            .map(|task| Ok(image(&page.images, &task["source"])?.as_slice()))
            .collect::<Result<Vec<_>, Error>>()?;
        let mut input = json!({"page_index":page.index});
        input["plan"] = native;
        let prepared = crate::legacy_model::native_ocr::detection::prepare_pixels(&input, &sources)?;
        drop(input);
        timings.add("ocr_detector_input", started, prepared.pixels.len());
        let Value::Object(fields) = prepared.plan else {
            return Err(error("Invalid detection plan"));
        };
        page.plan
            .as_object_mut()
            .ok_or_else(|| error("Invalid crop plan"))?
            .extend(fields);
        let mut pixels: BTreeMap<_, _> = prepared.pixels.into_iter().collect();
        let started = std::time::Instant::now();
        let tasks = array(&page.plan["detect"])?;
        if !tasks.is_empty() && page.flow.pending() == Some(Task::NativeText) {
            page.flow.missing_text();
        }
        let mut inputs = Vec::with_capacity(tasks.len());
        let mut rescore_flags = Vec::with_capacity(tasks.len());
        for task in tasks {
            let key = task["source"]
                .as_str()
                .ok_or_else(|| error("Invalid detection source"))?;
            let rgb = pixels
                .remove(key)
                .ok_or_else(|| error("Missing detector RGB pixels"))?;
            if let Some(folder) = std::env::var_os("RAPIDDOC_PARITY_TRACE") {
                let folder = std::path::PathBuf::from(folder);
                std::fs::create_dir_all(&folder).map_err(error)?;
                std::fs::write(folder.join(format!("{key}.rgb")), &rgb.data).map_err(error)?;
                super::parity_trace(
                    &format!("{key}-input.json"),
                    &json!({"width":rgb.w,"height":rgb.h,"task":task}),
                )?;
            }
            let unmasked = task
                .get("masks")
                .and_then(Value::as_array)
                .is_some_and(|m| m.is_empty());
            let is_body_text = task
                .get("original_label")
                .and_then(Value::as_str)
                .is_none_or(|l| l == "text")
                && task.get("native_row_bands").is_none();
            rescore_flags.push(unmasked && is_body_text);
            inputs.push(rgb);
        }
        let outputs = if inputs.is_empty() {
            vec![]
        } else {
            self.models.with_lazy("detector", resolve, |model| {
                model.detect_body_regions_with_rescore(inputs, &rescore_flags)
            })?
        };
        if outputs.len() != tasks.len() {
            return Err(error("Detector output count mismatch"));
        }
        let mut detections = Vec::with_capacity(tasks.len());
        let mut recovered_sources = BTreeSet::new();
        for (task, (values, recovered)) in tasks.iter().zip(outputs) {
            let key = task["source"].as_str().ok_or_else(|| error("Invalid detection source"))?;
            if recovered {
                if let Some(crop_source) = task.get("crop_source").and_then(Value::as_str) {
                    recovered_sources.insert(crop_source.to_owned());
                }
            }
            let boxes = wire(&values.iter().map(|d| d.points).collect::<Vec<_>>())?;
            super::parity_trace(&format!("{key}-boxes.json"), &boxes)?;
            detections.push(boxes);
        }
        timings.add("ocr_detector_execution", started, detections.len());
        let started = std::time::Instant::now();
        page.ocr_model_prefix = array(&page.plan["model"]["layout_dets"])?.len();
        let mut request = json!({"lang":r.lang,"page_index":page.index});
        request["plan"]["model"] = page.plan["model"].take();
        request["plan"]["detect"] = page.plan["detect"].clone();
        request["detections"] = Value::Array(detections);
        let recognized = op("plan_model_recognition", request)?;
        let mut decoded: Option<(String, rapiddoc_inference::crop::PipelineImage)> = None;
        for attempt in array(&recognized["crop_attempts"])? {
            let key = attempt["source"]
                .as_str()
                .ok_or_else(|| error("Invalid recognition source"))?;
            if decoded.as_ref().is_none_or(|(previous, _)| previous != key) {
                decoded = Some((
                    key.to_owned(),
                    rapiddoc_inference::crop::PipelineImage::decode(
                        image(&page.images, &attempt["source"])?,
                        16_000_000,
                    )?,
                ));
            }
            let points = serde::Deserialize::deserialize(&attempt["points"]).map_err(error)?;
            let crop = decoded.as_ref().unwrap().1.crop_pixels(points, 4_000_000)?;
            if let Some(id) = attempt["output"].as_str() {
                memory.images += 1;
                memory.pixels += crop.width * crop.height;
                if memory.images > rapiddoc_core::resources::limit(1000)
                    || memory.pixels > rapiddoc_core::resources::limit(32_000_000)
                {
                    return Err(Error {
                        code: ErrorCode::ResourceLimit,
                        message: "Recognition window exceeds image/pixel budget".into(),
                    });
                }
                if recovered_sources.contains(key) {
                    page.recovered_recognition_keys.insert(id.into());
                }
                page.recognition_pixels.insert(
                    id.into(),
                    rapiddoc_inference::recognition_batch::Image {
                        bgr: crop.bgr,
                        width: crop.width,
                        height: crop.height,
                    },
                );
            }
        }
        timings.add(
            "ocr_recognition_crop_preparation",
            started,
            array(&recognized["recognition"])?.len(),
        );
        let Value::Object(mut fields) = recognized else {
            return Err(error("Invalid recognition plan"));
        };
        fields.remove("crop_attempts");
        page.plan.as_object_mut().unwrap().extend(fields);
        Ok(())
    }
    pub(super) fn recognize_body(
        &mut self,
        pages: &mut [Page],
        resolve: &mut Resolver<'_>,
        progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        order_body_groups(
            &mut pages
                .iter_mut()
                .map(|p| (&mut p.plan, p.ocr_model_prefix))
                .collect::<Vec<_>>(),
        )?;
        let mut normal_images = vec![];
        let mut normal_positions = vec![];
        let mut recovered_images = vec![];
        let mut recovered_positions = vec![];
        let mut total_tasks = 0usize;
        for page in pages.iter_mut() {
            for task in array(&page.plan["recognition"])? {
                let key = task["source"]
                    .as_str()
                    .ok_or_else(|| error("Invalid recognition source"))?;
                let img = page
                    .recognition_pixels
                    .remove(key)
                    .ok_or_else(|| error("Missing recognition pixels"))?;
                if page.recovered_recognition_keys.remove(key) {
                    recovered_positions.push(total_tasks);
                    recovered_images.push(img);
                } else {
                    normal_positions.push(total_tasks);
                    normal_images.push(img);
                }
                total_tasks += 1;
            }
        }
        if let Some(folder) = std::env::var_os("RAPIDDOC_PARITY_TRACE") {
            use std::io::Write;
            let folder = std::path::PathBuf::from(folder);
            std::fs::create_dir_all(&folder).map_err(error)?;
            let first = pages.first().map(|p| p.index).unwrap_or(0);
            let mut bytes = std::io::BufWriter::new(
                std::fs::File::create(folder.join(format!("body-{first:03}.bgr")))
                    .map_err(error)?,
            );
            let mut sizes = vec![];
            let mut offset = 0;
            for image in normal_images.iter().chain(recovered_images.iter()) {
                bytes.write_all(&image.bgr).map_err(error)?;
                sizes.push(json!({"width":image.width,"height":image.height,"offset":offset,"length":image.bgr.len()}));
                offset += image.bgr.len();
            }
            bytes.flush().map_err(error)?;
            super::parity_trace(&format!("body-{first:03}.json"), &json!(sizes))?;
        }
        let mut results: Vec<Option<_>> = (0..total_tasks).map(|_| None).collect();
        if !normal_images.is_empty() {
            let started = std::time::Instant::now();
            let normal_res = self.models.recognize_images_with_progress(
                "recognizer",
                resolve,
                &normal_images,
                6,
                &mut |done, total| {
                    progress(Progress {
                        completed: Some(done),
                        elapsed_seconds: Some(started.elapsed().as_secs_f64()),
                        total: Some(total),
                        stage: "ocr_recognition",
                        page_index: None,
                        detail: Some(format!("crops {done}/{total}; batch_size=6")),
                    })
                },
            )?;
            for (pos, res) in normal_positions.into_iter().zip(normal_res) {
                results[pos] = Some(res);
            }
        }
        drop(normal_images);
        if !recovered_images.is_empty() {
            let recovered_res = self.models.recognize_images_with_progress(
                "recognizer",
                resolve,
                &recovered_images,
                6,
                &mut |_, _| Ok(()),
            )?;
            for (pos, res) in recovered_positions.into_iter().zip(recovered_res) {
                results[pos] = Some(res);
            }
        }
        drop(recovered_images);
        let mut offset = 0;
        for page in pages {
            let count = array(&page.plan["recognition"])?.len();
            let rows = results[offset..offset + count]
                .iter()
                .map(|r| {
                    let r = r.as_ref().unwrap();
                    (&r.text, r.confidence)
                })
                .collect::<Vec<_>>();
            offset += count;
            let mut request = json!({"results":rows});
            request["model"] = page.plan["model"].take();
            page.plan["model"] = op("apply_model_recognition", request)?;
        }
        Ok(())
    }
    pub(super) fn finalize(
        &mut self,
        pages: Value,
        ocr_pages: &[bool],
        images: Images,
        resolve: &mut Resolver<'_>,
    ) -> Result<Value, Error> {
        let targets = crate::legacy_post_ocr::plan(&pages)?;
        let pngs = targets
            .iter()
            .map(|t| image(&images, &t.image).map(|png| png.as_slice()))
            .collect::<Result<Vec<_>, Error>>()?;
        let results = if pngs.is_empty() {
            Ok(vec![])
        } else {
            self.models.with_lazy("recognizer", resolve, |model| {
                model.recognize_png_slices(&pngs, 6, &mut |_, _| Ok(()))
            })
        };
        let rows = match &results {
            Ok(items) => items
                .iter()
                .map(|r| (r.text.as_str(), r.confidence))
                .collect::<Vec<_>>(),
            // Reuse the low-confidence path to discard crops and repair flags.
            Err(err) if can_keep_native(&pages, &targets, err) => vec![("", 0.); targets.len()],
            Err(err) => return Err(err.clone()),
        };
        let mut request = json!({"pages":null,"results":rows});
        request["pages"] = pages;
        let pages = crate::legacy_post_ocr::apply(request)?;
        crate::legacy_page::finish_batch(pages, ocr_pages)
    }
}

#[test]
fn sparse_unicode_repair_only_tolerates_unavailable_optional_models() {
    let mut pages = json!([{"preproc_blocks":[{"type":"text","lines":[{"spans":[
        {"content":"native","_repair_native":true,"np_img":"retry"}
    ]}]}],"discarded_blocks":[]}]);
    let targets = crate::legacy_post_ocr::plan(&pages).unwrap();
    let mut error = Error {
        code: ErrorCode::ModelMissing,
        message: "recognizer".into(),
    };
    assert!(can_keep_native(&pages, &targets, &error));
    error.code = ErrorCode::ResourceLimit;
    assert!(!can_keep_native(&pages, &targets, &error));
    error.code = ErrorCode::RuntimeUnavailable;
    pages[0]["preproc_blocks"][0]["lines"][0]["spans"]
        .as_array_mut()
        .unwrap()
        .push(json!({"content":"","np_img":"required"}));
    let mixed = crate::legacy_post_ocr::plan(&pages).unwrap();
    assert!(!can_keep_native(&pages, &mixed, &error));
}
