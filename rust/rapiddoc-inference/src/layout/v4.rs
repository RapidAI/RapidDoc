use crate::{error, layout_geos::Context, layout_rectify, named::OutputRef};
use rapiddoc_core::{Error, ErrorCode};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub enum LayoutV4Rectification {
    None,
    QuarterTurns(u8),
    Homography {
        rgb: Vec<u8>,
        width: usize,
        height: usize,
        matrix: layout_rectify::Mat3,
        scale_ratio: f64,
        rot90_k: u8,
    },
}

// PaddleX S2R uses direct-successor edges and relative-order votes.
fn find_cycle(
    node: usize,
    edges: &[BTreeMap<usize, f32>],
    state: &mut [u8],
    path: &mut Vec<usize>,
) -> Option<Vec<usize>> {
    state[node] = 1;
    path.push(node);
    for &target in edges[node].keys() {
        if state[target] == 1 {
            let start = path.iter().position(|&item| item == target).unwrap();
            return Some(path[start..].to_vec());
        }
        if state[target] == 0 {
            if let Some(cycle) = find_cycle(target, edges, state, path) {
                return Some(cycle);
            }
        }
    }
    path.pop();
    state[node] = 2;
    None
}

fn root(parents: &[usize], mut node: usize) -> usize {
    while parents[node] != node {
        node = parents[node];
    }
    node
}

fn reading_order(
    queries: &[usize],
    relative: &[f32],
    successor: &[f32],
    stride: usize,
) -> Vec<usize> {
    let mut unique = queries.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let n = unique.len();
    let mut edges = vec![BTreeMap::new(); n];
    let mut scores = vec![vec![0.; n]; n];
    let mut votes = vec![0.; n];
    for (i, &source) in unique.iter().enumerate() {
        for (j, &target) in unique.iter().enumerate().filter(|(j, _)| *j != i) {
            let offset = source * stride + target;
            if successor[offset] > 0. {
                edges[i].insert(j, successor[offset]);
            }
            let logit = relative[offset];
            let weight = (-logit.abs()).exp();
            let score = if logit >= 0. { 1. } else { weight } / (1. + weight);
            scores[i][j] = score;
            votes[j] += score;
        }
    }
    loop {
        let mut state = vec![0; n];
        let mut path = Vec::new();
        let Some(cycle) = (0..n).find_map(|node| {
            (state[node] == 0)
                .then(|| find_cycle(node, &edges, &mut state, &mut path))
                .flatten()
        }) else {
            break;
        };
        let (source, target) = cycle
            .iter()
            .copied()
            .zip(cycle.iter().copied().cycle().skip(1))
            .min_by(|&(a, b), &(c, d)| edges[a][&b].total_cmp(&edges[c][&d]))
            .unwrap();
        edges[source].remove(&target);
    }

    let mut parents: Vec<_> = (0..n).collect();
    let mut indegree = vec![0; n];
    for (source, outgoing) in edges.iter().enumerate() {
        for &target in outgoing.keys() {
            let from = root(&parents, source);
            parents[from] = root(&parents, target);
            indegree[target] += 1;
        }
    }
    let mut by_root = vec![Vec::new(); n];
    for node in 0..n {
        by_root[root(&parents, node)].push(node);
    }
    let mut components: Vec<_> = by_root
        .into_iter()
        .filter(|nodes| !nodes.is_empty())
        .map(|nodes| {
            let mean = nodes.iter().map(|&node| votes[node]).sum::<f32>() / nodes.len() as f32;
            (mean, nodes)
        })
        .collect();
    components.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1[0].cmp(&b.1[0])));

    let mut rank = 0;
    let mut positions = vec![0; n];
    for (_, nodes) in components {
        let mut ready: Vec<_> = nodes
            .into_iter()
            .filter(|&node| indegree[node] == 0)
            .collect();
        while !ready.is_empty() {
            let score = |node: usize| {
                ready
                    .iter()
                    .map(|&other| f64::from(scores[node][other]))
                    .sum::<f64>()
            };
            let best = (0..ready.len())
                .max_by(|&a, &b| {
                    score(ready[a])
                        .total_cmp(&score(ready[b]))
                        .then(ready[b].cmp(&ready[a]))
                })
                .unwrap();
            let node = ready.swap_remove(best);
            positions[node] = rank;
            rank += 1;
            for &target in edges[node].keys() {
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    ready.push(target);
                }
            }
        }
    }
    queries
        .iter()
        .map(|query| positions[unique.binary_search(query).unwrap()])
        .collect()
}

struct Candidate {
    class: usize,
    score: f32,
    quad: [[f64; 2]; 4],
    bounds: [f64; 4],
}

impl Candidate {
    fn parse(row: &[f32; 10], label_count: usize, threshold: f32) -> Option<Self> {
        if !row.iter().all(|x| x.is_finite())
            || row[0] < 0.
            || row[0].fract() != 0.
            || row[0] as usize >= label_count
            || row[1] <= threshold
            || row[1] > 1.
        {
            return None;
        }
        let quad: [[f64; 2]; 4] =
            std::array::from_fn(|i| [row[2 + i * 2].into(), row[3 + i * 2].into()]);
        let [x, y] = quad[0];
        let bounds = quad.iter().skip(1).fold([x, y, x, y], |b, &[x, y]| {
            [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
        });
        Some(Self {
            class: row[0] as usize,
            score: row[1],
            quad,
            bounds,
        })
    }
}

fn has_two_column_children(
    [x0, y0, x1, y1]: [f64; 4],
    children: impl Iterator<Item = [f64; 4]>,
    page_width: usize,
    page_height: usize,
) -> bool {
    let (width, height) = (x1 - x0, y1 - y0);
    // Short lines can also contain disjoint detections on either side of a space.
    if width < 0.55 * page_width as f64
        || height < 0.35 * page_height as f64
        || height < 0.6 * width
    {
        return false;
    }

    let area = width * height;
    let mut nested: Vec<_> = children
        .filter_map(|[left, top, right, bottom]| {
            let child_area = (right - left) * (bottom - top);
            if child_area <= 0. || child_area >= 0.65 * area {
                return None;
            }
            let (l, t, r, b) = (left.max(x0), top.max(y0), right.min(x1), bottom.min(y1));
            (r > l && b > t && (r - l) * (b - t) >= 0.95 * child_area).then_some([l, t, r, b])
        })
        .collect();
    nested.sort_by(|a, b| a[0].total_cmp(&b[0]));

    let covers_column = |column: &[[f64; 4]]| {
        let [left, top, right, bottom] = column.iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |[l, t, r, b], child| {
                [
                    l.min(child[0]),
                    t.min(child[1]),
                    r.max(child[2]),
                    b.max(child[3]),
                ]
            },
        );
        let column_width = right - left;
        if column_width < 0.25 * width || top > y0 + 0.06 * height || bottom < y1 - 0.06 * height {
            return false;
        }
        // Use vertical union coverage so overlapping detections count once.
        let mut intervals: Vec<_> = column
            .iter()
            .filter(|[l, _, r, _]| r - l >= 0.8 * column_width)
            .map(|&[_, t, _, b]| (t, b))
            .collect();
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut end = top;
        let mut covered = 0.;
        for (start, stop) in intervals {
            covered += (stop - start.max(end)).max(0.);
            end = end.max(stop);
        }
        covered >= 0.85 * height
    };
    (1..nested.len()).any(|index| {
        let (left, right) = nested.split_at(index);
        let left_edge = left.iter().map(|b| b[2]).fold(f64::NEG_INFINITY, f64::max);
        right[0][0] - left_edge >= 0.018 * width && covers_column(left) && covers_column(right)
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct Check<'a> {
    pub labels: &'a [&'a str],
    pub width: usize,
    pub height: usize,
    pub threshold: f32,
    pub mode: &'a str,
    pub geos: Option<&'a Path>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Check<'_> {
    pub fn compare(
        &self,
        cpu: &ort::session::SessionOutputs<'_>,
        gpu: &ort::session::SessionOutputs<'_>,
        limit: usize,
    ) -> Result<Option<bool>, Error> {
        let decode_page = |out: &ort::session::SessionOutputs<'_>| {
            decode(
                crate::Model::output_views(out, limit)?,
                self.labels,
                self.width,
                self.height,
                self.threshold,
                self.mode,
                self.geos,
            )
        };
        let (left, turns) = decode_page(cpu)?;
        let (right, other) = decode_page(gpu)?;
        if turns != other || left.len() != right.len() {
            return Ok(Some(false));
        }
        if left.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            left.iter().zip(&right).all(|(a, b)| same_region(a, b)),
        ))
    }
}

#[cfg(any(test, not(target_arch = "wasm32")))]
fn same_region(a: &Value, b: &Value) -> bool {
    fn close(a: &Value, b: &Value, tol: f64) -> bool {
        match (a, b) {
            (Value::Array(xs), Value::Array(ys)) => {
                xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| close(x, y, tol))
            }
            (Value::Null, Value::Null) => true,
            _ => matches!((a.as_f64(),b.as_f64()),(Some(x),Some(y)) if (x-y).abs()<=tol),
        }
    }
    ["cls_id", "label", "coordinate", "order"]
        .iter()
        .all(|&k| a[k] == b[k])
        && close(&a["score"], &b["score"], 1e-3)
        && close(&a["polygon_points"], &b["polygon_points"], 0.1)
}

fn finalize_candidates(
    candidates: &[Candidate],
    queries: &[usize],
    relative: &[f32],
    successor: &[f32],
    query_stride: usize,
    labels: &[&str],
    width: usize,
    height: usize,
    mode: &str,
    geos: Option<&Path>,
) -> Result<Vec<Value>, Error> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let ranks = reading_order(queries, relative, successor, query_stride);
    let geometry = Context::load(geos.ok_or_else(|| {
        error(
            ErrorCode::RuntimeUnavailable,
            "PP-DocLayoutV4 requires GEOS",
        )
    })?)?;
    let polygons = candidates
        .iter()
        .map(|row| geometry.repaired_polygon(&row.quad))
        .collect::<Result<Vec<_>, _>>()?;
    let areas = polygons
        .iter()
        .map(|poly| poly.area())
        .collect::<Result<Vec<_>, _>>()?;
    let mut intersections = vec![vec![None; candidates.len()]; candidates.len()];
    let mut intersection = |a: usize, b: usize| {
        let [x0, y0, x1, y1] = candidates[a].bounds;
        let [u0, v0, u1, v1] = candidates[b].bounds;
        if x1 <= u0 || u1 <= x0 || y1 <= v0 || v1 <= y0 {
            return Ok(0.);
        }
        let cached = &mut intersections[a.min(b)][a.max(b)];
        if let Some(area) = *cached {
            return Ok(area);
        }
        let area = polygons[a].intersection_area(&polygons[b])?;
        *cached = Some(area);
        Ok::<_, Error>(area)
    };

    let mut indices: Vec<_> = (0..candidates.len()).collect();
    indices.sort_by(|&a, &b| {
        candidates[b]
            .score
            .total_cmp(&candidates[a].score)
            .then(b.cmp(&a))
    });
    let mut selected = Vec::new();
    'candidate: for i in indices {
        for &j in &selected {
            let inter = intersection(i, j)?;
            let iou = if candidates[i].class == candidates[j].class {
                0.6
            } else {
                0.98
            };
            if areas[i] > 0. && areas[j] > 0. && inter >= iou * (areas[i] + areas[j] - inter) {
                continue 'candidate;
            }
        }
        selected.push(i);
    }
    let area_limit = width as f64 * height as f64 * if width > height { 0.82 } else { 0.93 };
    let keep_image = |i: usize| labels[candidates[i].class] != "image" || areas[i] <= area_limit;
    if selected.iter().copied().any(keep_image) {
        selected.retain(|&i| keep_image(i));
    }
    let large: Vec<_> = selected
        .iter()
        .copied()
        .filter(|&i| {
            matches!(
                labels[candidates[i].class],
                "chart" | "display_formula" | "doc_title" | "inline_formula" | "paragraph_title"
            )
        })
        .collect();
    let mut survivors = Vec::new();
    'containment: for i in selected {
        if areas[i] <= 0. {
            continue;
        }
        for &j in &large {
            if i != j && intersection(i, j)? >= 0.9 * areas[i] {
                continue 'containment;
            }
        }
        survivors.push(i);
    }
    let mut survivors: Vec<_> = survivors
        .iter()
        .copied()
        .filter(|&i| {
            let parent = &candidates[i];
            !matches!(labels[parent.class], "content" | "text")
                || !has_two_column_children(
                    parent.bounds,
                    survivors.iter().copied().filter_map(|j| {
                        (i != j && candidates[j].class == parent.class)
                            .then_some(candidates[j].bounds)
                    }),
                    width,
                    height,
                )
        })
        .collect();
    survivors.sort_by(|&a, &b| {
        ranks[a]
            .cmp(&ranks[b])
            .then(candidates[b].score.total_cmp(&candidates[a].score))
            .then(a.cmp(&b))
    });

    let clip = |x: f64, y: f64| [x.clamp(0., width as f64), y.clamp(0., height as f64)];
    let mut regions = Vec::new();
    for i in survivors {
        let row = &candidates[i];
        let [x0, y0, x1, y1] = row.bounds.map(f64::round_ties_even);
        let [x0, y0] = clip(x0, y0);
        let [x1, y1] = clip(x1, y1);
        if x0 < x1 && y0 < y1 {
            regions.push(json!({
                "cls_id": row.class, "label": labels[row.class], "score": row.score,
                "coordinate": [x0, y0, x1, y1], "order": regions.len(),
                "polygon_points": (mode != "rect").then(|| row.quad.map(|[x, y]| clip(x, y))),
            }));
        }
    }
    Ok(regions)
}

pub(crate) fn decode(
    outputs: BTreeMap<String, OutputRef<'_>>,
    labels: &[&str],
    width: usize,
    height: usize,
    threshold: f32,
    mode: &str,
    geos: Option<&Path>,
) -> Result<(Vec<Value>, u8), Error> {
    let (regions, rect) = decode_with_rectification(
        outputs, None, labels, width, height, threshold, mode, geos, false,
    )?;
    let turns = match rect {
        LayoutV4Rectification::QuarterTurns(k) => k,
        LayoutV4Rectification::Homography { rot90_k, .. } => rot90_k,
        LayoutV4Rectification::None => 0,
    };
    Ok((regions, turns))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_with_rectification(
    outputs: BTreeMap<String, OutputRef<'_>>,
    rgb: Option<&[u8]>,
    labels: &[&str],
    width: usize,
    height: usize,
    threshold: f32,
    mode: &str,
    geos: Option<&Path>,
    allow_rectify: bool,
) -> Result<(Vec<Value>, LayoutV4Rectification), Error> {
    let bad_outputs = || error(ErrorCode::InvalidInput, "Invalid PP-DocLayoutV4 outputs");
    let Some(OutputRef::Float32 {
        shape: [row_count, 10],
        values: rows,
    }) = outputs.get("fetch_name_0")
    else {
        return Err(bad_outputs());
    };
    let Some(OutputRef::Int32 {
        shape: [1],
        values: [count],
    }) = outputs.get("fetch_name_1")
    else {
        return Err(bad_outputs());
    };
    let Some(OutputRef::Int64 {
        shape: [1, query_count],
        values: queries,
    }) = outputs.get("fetch_name_2")
    else {
        return Err(bad_outputs());
    };
    let matrix = |name| match outputs.get(name) {
        Some(OutputRef::Float32 { shape, values }) if *shape == [1, *query_count, *query_count] => {
            Ok(*values)
        }
        _ => Err(bad_outputs()),
    };
    let relative = matrix("fetch_name_3")?;
    let successor = matrix("fetch_name_4")?;
    let Some(OutputRef::Float32 {
        shape: [1, 5],
        values: warp,
    }) = outputs.get("fetch_name_5")
    else {
        return Err(bad_outputs());
    };
    let turns = page_quarter_turns(warp[0], warp[1]);
    if *count < 0
        || i64::from(*count) != *row_count
        || *row_count > *query_count
        || !(1..=300).contains(query_count)
        || queries
            .iter()
            .take(*count as usize)
            .any(|&q| !(0..*query_count).contains(&q))
        || !threshold.is_finite()
        || !(0. ..=1.).contains(&threshold)
    {
        return Err(bad_outputs());
    }
    let (candidates, queries): (Vec<_>, Vec<_>) = rows
        .as_chunks::<10>()
        .0
        .iter()
        .take(*count as usize)
        .zip(*queries)
        .filter_map(|(row, &query)| {
            Candidate::parse(row, labels.len(), threshold).map(|row| (row, query as usize))
        })
        .collect();
    if allow_rectify {
        if let (Some(src_rgb), Some(correction)) = (
            rgb,
            layout_rectify::plan_page_correction(width, height, warp),
        ) {
            if correction.homography.is_some() {
                let raw_quads: Vec<_> = candidates.iter().map(|c| c.quad).collect();
                let raw_labels: Vec<&str> = candidates.iter().map(|c| labels[c.class]).collect();
                if let Some(rectified) = layout_rectify::rectify_rgb_image(
                    src_rgb,
                    width,
                    height,
                    correction.clone(),
                    &raw_quads,
                    &raw_labels,
                ) {
                    let mut proj_candidates = Vec::with_capacity(candidates.len());
                    let mut proj_queries = Vec::with_capacity(queries.len());
                    for (cand, &q) in candidates.iter().zip(&queries) {
                        if let Some(quad) =
                            layout_rectify::transform_quad_projective(cand.quad, rectified.matrix)
                        {
                            let bounds = [
                                quad.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
                                quad.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
                                quad.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
                                quad.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
                            ];
                            proj_candidates.push(Candidate {
                                class: cand.class,
                                score: cand.score,
                                quad,
                                bounds,
                            });
                            proj_queries.push(q);
                        }
                    }
                    let regions = finalize_candidates(
                        &proj_candidates,
                        &proj_queries,
                        relative,
                        successor,
                        *query_count as usize,
                        labels,
                        rectified.width,
                        rectified.height,
                        mode,
                        geos,
                    )?;
                    if !regions.is_empty() {
                        return Ok((
                            regions,
                            LayoutV4Rectification::Homography {
                                rgb: rectified.rgb,
                                width: rectified.width,
                                height: rectified.height,
                                matrix: rectified.matrix,
                                scale_ratio: rectified.scale_ratio,
                                rot90_k: rectified.correction.rot90_k,
                            },
                        ));
                    }
                }
                let fallback_k = correction.rot90_k;
                let regions = finalize_candidates(
                    &candidates,
                    &queries,
                    relative,
                    successor,
                    *query_count as usize,
                    labels,
                    width,
                    height,
                    mode,
                    geos,
                )?;
                return Ok((
                    regions,
                    if fallback_k != 0 {
                        LayoutV4Rectification::QuarterTurns(fallback_k)
                    } else {
                        LayoutV4Rectification::None
                    },
                ));
            }
        }
    }
    let regions = finalize_candidates(
        &candidates,
        &queries,
        relative,
        successor,
        *query_count as usize,
        labels,
        width,
        height,
        mode,
        geos,
    )?;
    Ok((
        regions,
        if turns != 0 {
            LayoutV4Rectification::QuarterTurns(turns)
        } else {
            LayoutV4Rectification::None
        },
    ))
}

fn page_quarter_turns(roll: f32, confidence: f32) -> u8 {
    if !roll.is_finite() || !(0.9..=1.).contains(&confidence) {
        return 0;
    }
    (-(f64::from(roll) / 90.).round_ties_even()).rem_euclid(4.) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_checks_page_semantics() {
        let region = json!({"cls_id": 1, "label": "text", "order": 0,
            "coordinate":[1,2,3,4], "polygon_points":[[1.01,2.02]], "score":0.95});
        let mut other = region.clone();
        other["score"] = json!(0.9501);
        other["polygon_points"][0][0] = json!(1.02);
        assert!(same_region(&region, &other));
        for (key, value) in [
            ("order", json!(1)), ("label", json!("image")), ("cls_id", json!(2)),
            ("coordinate", json!([1,2,3,5])), ("score", json!(0.98)),
            ("polygon_points", json!([[1.2,2.02]])),
        ] {
            let mut changed = other.clone();
            changed[key] = value;
            assert!(!same_region(&region, &changed));
        }
    }

    #[test]
    fn only_replaces_a_parent_when_both_columns_cover_its_height() {
        let parent = [50., 120., 750., 850.];
        let mut children = [
            [57., 128., 381., 842.],
            [402., 129., 744., 460.],
            [421., 491., 734., 830.],
        ];
        assert!(has_two_column_children(
            parent,
            children.into_iter(),
            800,
            1000
        ));
        children[2][3] = 690.;
        assert!(!has_two_column_children(
            parent,
            children.into_iter(),
            800,
            1000
        ));
    }

    #[test]
    fn corrects_confident_quarter_turns() {
        for (roll, confidence, expected) in [
            (91., 0.94, 3),
            (-91., 0.98, 1),
            (179., 0.95, 2),
            (90., 0.89, 0),
            (8., 0.99, 0),
            (f32::NAN, 1., 0),
        ] {
            assert_eq!(page_quarter_turns(roll, confidence), expected);
        }
    }

    #[test]
    fn reads_successor_chain_with_duplicate_queries_and_a_weak_cycle() {
        let relative = [0., 4., 4., -4., 0., 4., -4., -4., 0.];
        let successor = [0., 5., -1., -1., 0., 5., 1., -1., 0.];
        assert_eq!(
            reading_order(&[2, 0, 1, 0], &relative, &successor, 3),
            vec![2, 0, 1, 0],
        );
    }
}
