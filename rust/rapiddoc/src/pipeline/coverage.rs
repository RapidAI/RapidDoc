//! Compare character coverage only on pages with native titles and text.
use serde_json::Value;

pub(super) struct Probe {
    centers: Vec<(f64, f64)>,
    native: f64,
    max_blocks: usize,
}

fn prose(item: &Value) -> bool {
    matches!(item["category_id"].as_u64(), Some(0 | 1))
}

fn coverage(items: &[Value], centers: &[(f64, f64)]) -> f64 {
    let boxes: Vec<_> = items
        .iter()
        .filter(|item| prose(item))
        .filter_map(|item| {
            let p = &item["poly"];
            Some([
                p[0].as_f64()?,
                p[1].as_f64()?,
                p[4].as_f64()?,
                p[5].as_f64()?,
            ])
        })
        .collect();
    centers
        .iter()
        .filter(|&&(x, y)| {
            boxes
                .iter()
                .any(|b| b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3])
        })
        .count() as f64
        / centers.len() as f64
}

impl Probe {
    pub(super) fn new(
        page: &Value,
        layout: &Value,
        width: f64,
        height: f64,
        threshold: f64,
    ) -> Option<Self> {
        let items = layout.as_array()?;
        let chars = page["chars"].as_array()?;
        let w = page["size"][0].as_f64()?;
        let h = page["size"][1].as_f64()?;
        if w <= 0.
            || h <= 0.
            || chars.len() < 80
            || page["rotation"].as_f64().unwrap_or(0.) != 0.
            || items.is_empty()
            || !items.iter().all(prose)
        {
            return None;
        }
        let centers: Vec<_> = chars
            .iter()
            .step_by(chars.len().div_ceil(1024))
            .filter_map(|c| {
                if c["char"].as_str()?.trim().is_empty() {
                    return None;
                }
                let b = &c["bbox"];
                Some((
                    (b[0].as_f64()? + b[2].as_f64()?) * width / (2. * w),
                    (b[1].as_f64()? + b[3].as_f64()?) * height / (2. * h),
                ))
            })
            .collect();
        if centers.len() < 64 {
            return None;
        }
        let native = coverage(items, &centers);
        (native < threshold).then_some(Self {
            centers,
            native,
            max_blocks: 12.max(items.len() * 3),
        })
    }

    pub(super) fn improves(&self, candidate: &Value) -> bool {
        candidate.as_array().is_some_and(|items| {
            items.len() <= self.max_blocks && coverage(items, &self.centers) >= self.native + 0.05
        })
    }
}

#[test]
fn native_coverage_protects_media_and_requires_gain() {
    use serde_json::json;
    let chars: Vec<_> = (0..100)
        .map(|x| json!({"char":"A","bbox":[x,5,x+1,10]}))
        .collect();
    let page = json!({"size":[100,50],"chars":chars});
    let layout = json!([{"category_id":1,"poly":[0,0,100,0,100,100,0,100]}]);
    let probe = Probe::new(&page, &layout, 200., 100., 0.9).unwrap();
    assert!(!probe.improves(&layout));
    let full = json!({"category_id":1,"poly":[0,0,200,0,200,100,0,100]});
    assert!(probe.improves(&json!([full])));
    assert!(!probe.improves(&json!(vec![full; 13])));
    assert!(Probe::new(&page, &json!([{"category_id":5}]), 200., 100., 0.9).is_none());
    assert!(Probe::new(&page, &layout, 200., 100., 0.).is_none());
}
