//! 逐规则迁移 _optimize_formula_number_blocks；先邻块，再几何同排候选。
use super::*;
use rapiddoc_native::text_boundary::python_space;

fn array_or_empty<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], Error> {
    match value.get(key) {
        None => Ok(&[]),
        Some(Value::Array(a)) => Ok(a),
        _ => Err(invalid()),
    }
}
fn extract_text(block: &Value, work: &mut Work) -> Result<String, Error> {
    let mut text = String::new();
    for line in array_or_empty(block, "lines")? {
        for span in array_or_empty(line, "spans")? {
            if span["type"] == "text" {
                let content = match span.get("content") {
                    None => "",
                    Some(Value::String(s)) => s,
                    _ => return Err(invalid()),
                };
                work.charge(content.len())?;
                text.push_str(content);
            }
        }
    }
    Ok(text.trim_matches(python_space).to_owned())
}
fn full_to_half(text: &str) -> String {
    text.chars()
        .map(|c| {
            let n = c as u32;
            if (0xff01..=0xff5e).contains(&n) {
                char::from_u32(n - 0xfee0).unwrap()
            } else {
                c
            }
        })
        .collect()
}

fn tag(text: &str) -> String {
    let mut text = full_to_half(text.trim_matches(python_space));
    if let Some(stripped) = text.strip_prefix('(') {
        text = stripped.trim_matches(python_space).into();
    }
    if let Some(stripped) = text.strip_suffix(')') {
        text = stripped.trim_matches(python_space).into();
    }
    text
}
fn append(block: &mut Value, tag: &str, work: &mut Work) -> Result<bool, Error> {
    if tag.is_empty() {
        return Ok(false);
    }
    let Some(lines) = block.as_object_mut().ok_or_else(invalid)?.get_mut("lines") else {
        return Ok(false);
    };
    for line in lines.as_array_mut().ok_or_else(invalid)? {
        let Some(spans) = line.as_object_mut().ok_or_else(invalid)?.get_mut("spans") else {
            continue;
        };
        for span in spans.as_array_mut().ok_or_else(invalid)? {
            if span["type"] != "interline_equation" {
                continue;
            }
            if !truth(&span["content"]) {
                return Ok(false);
            }
            let formula = span["content"].as_str().ok_or_else(invalid)?;
            work.charge(formula.len() + tag.len())?;
            let suffix = format!("\\tag{{{tag}}}");
            if formula.contains("\\tag{") {
                return Ok(formula.contains(&suffix));
            }
            span["content"] = json!(format!("{formula}{suffix}"));
            return Ok(true);
        }
    }
    Ok(false)
}
fn validate(pages: &Value) -> Result<(), Error> {
    let mut nodes = 0;
    let mut bytes = 0;
    let mut stack = vec![(pages, 0usize)];
    while let Some((v, depth)) = stack.pop() {
        nodes += 1;
        if nodes > rapiddoc_core::resources::limit(200_000)
            || depth > rapiddoc_core::resources::limit(64)
        {
            return Err(limit());
        }
        match v {
            Value::Array(a) => {
                if nodes + stack.len() + a.len() > rapiddoc_core::resources::limit(200_000) {
                    return Err(limit());
                }
                stack.extend(a.iter().map(|v| (v, depth + 1)));
            }
            Value::Object(o) => {
                bytes += o.keys().map(String::len).sum::<usize>();
                stack.extend(o.values().map(|v| (v, depth + 1)));
            }
            Value::String(s) => bytes += s.len(),
            _ => {}
        }
        if bytes > rapiddoc_core::resources::limit(2_000_000) {
            return Err(limit());
        }
    }
    let pages = pages.as_array().ok_or_else(invalid)?;
    if pages.len() > rapiddoc_core::resources::limit(1000) {
        return Err(limit());
    }
    let (mut blocks, mut lines) = (0usize, 0usize);
    for page in pages {
        if !page.is_object() {
            return Err(invalid());
        }
        let page_blocks = array_or_empty(page, "preproc_blocks")?;
        blocks += page_blocks.len();
        if blocks > rapiddoc_core::resources::limit(1000) {
            return Err(limit());
        }
        for block in page_blocks {
            if !block.is_object() {
                return Err(invalid());
            }
            let block_lines = array_or_empty(block, "lines")?;
            lines += block_lines.len();
            if lines > rapiddoc_core::resources::limit(10_000) {
                return Err(limit());
            }
            for line in block_lines {
                if !line.is_object() {
                    return Err(invalid());
                }
                for span in array_or_empty(line, "spans")? {
                    if !span.is_object() {
                        return Err(invalid());
                    }
                }
            }
        }
    }
    Ok(())
}

/// 返回页列表副本，仅修改 preproc_blocks；应在 para_split 之前执行。
/// 保留未知字段和旧 para_blocks；不执行 OCR、数学模型或跨页表格处理。
pub fn optimize(pages: &Value) -> Result<Value, Error> {
    validate(pages)?;
    optimize_validated(pages.clone())
}

pub(super) fn optimize_owned(pages: Value) -> Result<Value, Error> {
    validate(&pages)?;
    optimize_validated(pages)
}

fn optimize_validated(mut pages: Value) -> Result<Value, Error> {
    let mut work = Work(0);
    for page in pages.as_array_mut().unwrap() {
        let mut blocks = match page.get_mut("preproc_blocks") {
            None => Vec::new(),
            Some(Value::Array(blocks)) => std::mem::take(blocks),
            _ => return Err(invalid()),
        };
        let mut kept = Vec::new();
        for index in 0..blocks.len() {
            if blocks[index]["type"] != "formula_number" {
                kept.push(index);
                continue;
            }
            let text = extract_text(&blocks[index], &mut work)?;
            let tag = tag(&text);
            if index > 0
                && blocks[index - 1]["type"] == "interline_equation"
                && append(&mut blocks[index - 1], &tag, &mut work)?
            {
                continue;
            }
            if index + 1 < blocks.len()
                && blocks[index + 1]["type"] == "interline_equation"
                && (index + 2 >= blocks.len() || blocks[index + 2]["type"] != "formula_number")
                && append(&mut blocks[index + 1], &tag, &mut work)?
            {
                continue;
            }
            coord(&blocks[index]["bbox"], false)?;
            let number = bb(&blocks[index]["bbox"]);
            let width = match page.get("page_size") {
                None => 0.,
                Some(Value::Array(size)) => size
                    .first()
                    .and_then(Value::as_f64)
                    .filter(|n| n.is_finite() && n.abs() <= 1_000_000.)
                    .ok_or_else(invalid)?,
                _ => return Err(invalid()),
            };
            let mut closest = None;
            let mut delta = f64::INFINITY;
            for (i, candidate) in blocks.iter().enumerate() {
                if candidate["type"] != "interline_equation" {
                    continue;
                }
                work.charge(1)?;
                coord(&candidate["bbox"], false)?;
                let eq = bb(&candidate["bbox"]);
                let overlap = (number[3].min(eq[3]) - number[1].max(eq[1])).max(0.);
                let height = (number[3] - number[1]).min(eq[3] - eq[1]);
                let gap = (number[0] - eq[2]).max(0.);
                if height > 0.
                    && overlap / height >= 0.5
                    && number[0] >= eq[0]
                    && gap <= 0.4 * width
                {
                    let distance = ((eq[1] + eq[3]) - (number[1] + number[3])).abs();
                    if distance < delta {
                        closest = Some(i);
                        delta = distance;
                    }
                }
            }
            if let Some(i) = closest {
                if append(&mut blocks[i], &tag, &mut work)? {
                    continue;
                }
            }
            if text.is_empty() {
                continue;
            }
            blocks[index]["type"] = json!("text");
            kept.push(index);
        }
        // 已放入结果的公式仍会被后续编号修改，保持旧对象引用所产生的最终内容。
        page["preproc_blocks"] = Value::Array(
            kept.into_iter().map(|i| blocks[i].take()).collect(),
        );
    }
    Ok(pages)
}

fn numeric_label(text: &str) -> Option<u32> {
    (1..=4)
        .contains(&text.len())
        .then_some(text)
        .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|text| text.parse().ok())
}

fn equation_content(block: &Value) -> Result<&str, Error> {
    for line in array_or_empty(block, "lines")? {
        for span in array_or_empty(line, "spans")? {
            if span["type"] == "interline_equation" {
                return Ok(span["content"].as_str().unwrap_or_default());
            }
        }
    }
    Ok("")
}

fn bbox(block: &Value) -> Option<[f64; 4]> {
    let [l, t, r, b] = block["bbox"].as_array()?.as_slice() else {
        return None;
    };
    Some([l.as_f64()?, t.as_f64()?, r.as_f64()?, b.as_f64()?])
}

/// Recover an OCR number beneath a centered equation when the previous
/// equation already has the immediately preceding tag in the same column.
pub(crate) fn recover_ocr_numbers(page: &mut Value) -> Result<(), Error> {
    let Some(width) = page["page_size"][0].as_f64().filter(|&width| width > 0.) else {
        return Ok(());
    };
    let Some(blocks) = page["preproc_blocks"].as_array_mut() else {
        return Ok(());
    };
    let mut work = Work(0);
    let mut previous = None;
    let mut removed = Vec::new();
    for i in 0..blocks.len() {
        if blocks[i]["type"] != "interline_equation" {
            continue;
        }
        let equation = &blocks[i];
        let content = equation_content(equation)?;
        let anchor = previous.take();
        // Record only existing tags. Recovered tags must not seed another recovery.
        previous = content
            .trim_end_matches(python_space)
            .rsplit_once("\\tag{")
            .and_then(|(_, suffix)| numeric_label(suffix.strip_suffix('}')?))
            .zip(bbox(equation));
        let (Some((anchor_number, anchor_box)), Some([eq_left, eq_top, eq_right, eq_bottom])) =
            (anchor, bbox(equation))
        else {
            continue;
        };
        if content.is_empty() || content.contains("\\tag{") || i + 2 >= blocks.len() {
            continue;
        }
        let number = &blocks[i + 1];
        let prose = &blocks[i + 2];
        if number["type"] != "text" || prose["type"] != "text" {
            continue;
        }
        let [line] = array_or_empty(number, "lines")? else {
            continue;
        };
        let spans = array_or_empty(line, "spans")?;
        if spans.is_empty() || spans.iter().any(|span| span["type"] != "text") {
            continue;
        }
        let label = full_to_half(&extract_text(number, &mut work)?);
        let Some(label) = label
            .strip_prefix('(')
            .and_then(|label| label.strip_suffix(')'))
            .map(|label| label.trim_matches(python_space))
        else {
            continue;
        };
        if numeric_label(label) != Some(anchor_number + 1) {
            continue;
        }
        let (Some([nx, ny, nr, nb]), Some([px, py, pr, _])) = (bbox(number), bbox(prose)) else {
            continue;
        };
        let height = nb - ny;
        let eq_center = (eq_left + eq_right) / 2.;
        let anchor_center = (anchor_box[0] + anchor_box[2]) / 2.;
        if height > 0.
            && nr - nx > 0.
            && nr - nx <= 3. * height
            && pr - px >= 0.55 * width
            && (eq_center - width / 2.).abs() <= 0.12 * width
            && (anchor_center - eq_center).abs() <= 0.15 * width
            && anchor_box[3] <= eq_top
            && ny - eq_bottom > 0.
            && ny - eq_bottom <= 1.6 * height
            && py - nb > 0.
            && py - nb <= 2.5 * height
            && (0.15 * height..=1.5 * height).contains(&(nx - px))
            && nr < eq_center
            && extract_text(prose, &mut work)?.chars().count() >= 8
            && append(&mut blocks[i], label, &mut work)?
        {
            removed.push(i + 1);
        }
    }
    let mut removed = removed.into_iter().peekable();
    let mut index = 0;
    blocks.retain(|_| {
        let keep = removed.next_if_eq(&index).is_none();
        index += 1;
        keep
    });
    Ok(())
}

#[cfg(test)]
mod ocr_number_tests {
    use super::*;

    fn block(kind: &str, bbox: [u32; 4], content: &str, index: usize) -> Value {
        json!({"type":kind,"bbox":bbox,"index":index,
               "lines":[{"spans":[{"type":kind,"content":content,"bbox":bbox}]}]})
    }

    fn page() -> Value {
        json!({"page_size":[1080,1527],"preproc_blocks":[
            block("interline_equation", [362,352,713,430], r"\mu_0 mg=6\tag{11}", 0),
            block("text", [50,688,166,749], "可见", 1),
            block("interline_equation", [278,852,802,936], r"kx'-mg<\mu_0Mg", 2),
            block("text", [82,1019,190,1082], "（１２）", 3),
            block("text", [49,1192,970,1258], "所以 A 只能停在这里，系统静止。", 4),
        ]})
    }

    #[test]
    fn recovers_detached_ocr_label_without_reordering_other_blocks() {
        let mut page = page();
        let old = optimize(&json!([page])).unwrap();
        assert_eq!(old[0], page);
        let before = page["preproc_blocks"].as_array().unwrap().clone();
        recover_ocr_numbers(&mut page).unwrap();
        let got = page["preproc_blocks"].as_array().unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(
            [&got[0], &got[1], &got[3]],
            [&before[0], &before[1], &before[4]]
        );
        assert_eq!(
            equation_content(&got[2]).unwrap(),
            r"kx'-mg<\mu_0Mg\tag{12}"
        );
        let once = page.clone();
        recover_ocr_numbers(&mut page).unwrap();
        assert_eq!(page, once);
    }

    #[test]
    fn preserves_unrelated_and_ambiguous_ocr_numbers() {
        for case in [
            "no anchor",
            "list item",
            "nonsequential",
            "other column",
            "too far",
            "already tagged",
            "mixed spans",
        ] {
            let mut page = page();
            let blocks = page["preproc_blocks"].as_array_mut().unwrap();
            match case {
                "no anchor" => blocks[0]["lines"][0]["spans"][0]["content"] = json!("x"),
                "list item" => {
                    blocks[3]["lines"][0]["spans"][0]["content"] = json!("(12) List item")
                }
                "nonsequential" => blocks[3]["lines"][0]["spans"][0]["content"] = json!("(22)"),
                "other column" => {
                    blocks[0]["bbox"] = json!([80, 352, 420, 430]);
                    blocks[2]["bbox"] = json!([80, 852, 420, 936]);
                    blocks[3]["bbox"] = json!([610, 1019, 720, 1082]);
                    blocks[4]["bbox"] = json!([570, 1192, 1040, 1258]);
                }
                "too far" => blocks[3]["bbox"] = json!([82, 1100, 190, 1163]),
                "already tagged" => {
                    blocks[2]["lines"][0]["spans"][0]["content"] = json!(r"x\tag{10}")
                }
                "mixed spans" => blocks[3]["lines"][0]["spans"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"inline_equation","content":"x"})),
                _ => unreachable!(),
            }
            let expected = page.clone();
            recover_ocr_numbers(&mut page).unwrap();
            assert_eq!(page, expected, "{case}");
        }
    }
}
