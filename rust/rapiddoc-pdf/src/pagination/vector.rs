//! Conservative content-stream slicing. PDFium checks the emitted character geometry.

use super::*;
use flate2::bufread::ZlibDecoder;
use lopdf::content::{Content, Operation};
use std::{collections::BTreeMap, io::Read, ops::Range};

const CONTENT_LIMIT: usize = 4 * 1024 * 1024;
const OP_LIMIT: usize = 100_000;
const CHAR_LIMIT: usize = 100_000;

#[derive(Default)]
pub(super) struct Characters(BTreeMap<u32, Vec<[f64; 2]>>);
pub(super) type Check = (usize, [f64; 2], f64, Characters);

impl Characters {
    fn push(&mut self, code: u32, point: [f64; 2]) {
        self.0.entry(code).or_default().push(point);
    }

    fn matches(&self, mut actual: Self) -> bool {
        if !self.0.keys().eq(actual.0.keys()) {
            return false;
        }
        let order = |a: &[f64; 2], b: &[f64; 2]| {
            (a[1] * 10.)
                .round()
                .total_cmp(&(b[1] * 10.).round())
                .then_with(|| a[0].total_cmp(&b[0]))
        };
        self.0.iter().all(|(key, expected)| {
            let got = actual.0.get_mut(key).unwrap();
            let mut expected = expected.clone();
            got.sort_by(order);
            expected.sort_by(order);
            got.len() == expected.len()
                && got
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]) <= 0.15)
        })
    }
}

pub(super) fn plan(
    page: &RasterPage<'_>,
    source: &SourcePage,
    links: &[Link],
    options: &LongPagePaginationOptions,
    limits: &Limits,
    remaining: usize,
    pixels_left: &mut usize,
) -> ResultOrOriginal<(Vec<[f64; 2]>, Vec<Characters>)> {
    let chars = page.characters(
        CHAR_LIMIT
            .min(limits.max_chars_per_page)
            .min(limits.max_total_chars),
    )?;
    let visual = chars
        .iter()
        .map(|ch| {
            let rect = source.transform.rect(Rect::try_from(ch.bounds)?)?;
            let point = source.transform.point(ch.origin)?;
            Ok((ch.code, point, <[f64; 4]>::from(rect)))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let protected: Vec<_> = visual
        .iter()
        .map(|(_, _, rect)| [rect[1] - 1., rect[3] + 1.])
        .collect();
    let (_, height, scale, cuts) = find_raster_cuts(
        page,
        source,
        links,
        options,
        limits,
        remaining,
        pixels_left,
        &protected,
    )?;
    let ranges: Vec<_> = cuts
        .windows(2)
        .map(|c| range_points(c[0], c[1], scale, height, source.height))
        .collect();
    let mut checks: Vec<_> = ranges.iter().map(|_| Characters::default()).collect();
    for (code, origin, [left, top, right, bottom]) in visual {
        let center = (top + bottom) / 2.;
        if center < 0. || center > source.height || left >= source.width || right <= 0. {
            return Err(Skip("off_page_character"));
        }
        let index = owner(&ranges, center);
        let [start, end] = ranges[index];
        if top < start - 0.15 || bottom > end + 0.15 {
            return Err(Skip("character_crosses_cut"));
        }
        checks[index].push(code, [origin[0], origin[1] - start]);
    }
    Ok((ranges, checks))
}

pub(super) fn verify(
    library: &Path,
    bytes: &[u8],
    count: usize,
    checks: &[Check],
    limits: &Limits,
) -> ResultOrOriginal<()> {
    let valid = with_raster_document(library, bytes, |doc| {
        if count != doc.page_count() {
            return Ok(false);
        }
        for (index, range, width, expected) in checks {
            if !doc.with_page(*index, |page| {
                let [w, h] = page.size();
                let height = range[1] - range[0];
                if (w - width).abs() > 0.02 || (h - height).abs() > 0.02 {
                    return Ok(false);
                }
                let mut actual = Characters::default();
                for ch in page.characters(CHAR_LIMIT.min(limits.max_chars_per_page))? {
                    actual.push(ch.code, [ch.origin[0], height - ch.origin[1]]);
                }
                Ok(expected.matches(actual))
            })? {
                return Ok(false);
            }
        }
        Ok(true)
    })?;
    if !valid {
        return Err(Skip("character_geometry_mismatch"));
    }
    Ok(())
}

pub(super) fn read_operations(
    doc: &Document,
    source: &SourcePage,
) -> ResultOrOriginal<Vec<Operation>> {
    let page = &source.dictionary;
    if has_any(page, &[b"StructParent", b"StructParents", b"Group"]) {
        return Err(Skip("unsupported_vector_page_structure"));
    }
    if let Ok(resources) = page.get_deref(b"Resources", doc) {
        let resources = resources.as_dict()?;
        if resources.has(b"Pattern") {
            return Err(Skip("unsupported_vector_resources"));
        }
        if let Ok(objects) = resources.get_deref(b"XObject", doc) {
            for (_, value) in objects.as_dict()?.iter() {
                let object = doc.dereference(value)?.1.as_stream()?;
                if object.dict.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Image")
                    || object.dict.has(b"OC")
                {
                    return Err(Skip("unsupported_vector_xobject"));
                }
            }
        }
        if let Ok(states) = resources.get_deref(b"ExtGState", doc) {
            for (_, state) in states.as_dict()?.iter() {
                let state = doc.dereference(state)?.1.as_dict()?;
                if state.has(b"Font") {
                    return Err(Skip("unsupported_vector_graphics_state"));
                }
            }
        }
    }
    read_content_operations(doc, page)
}

pub(super) fn read_content_operations(
    doc: &Document,
    page: &Dictionary,
) -> ResultOrOriginal<Vec<Operation>> {
    let contents = page
        .get_deref(b"Contents", doc)
        .map_err(|_| Skip("empty_long_page"))?;
    let streams = match contents {
        Object::Array(streams) => streams.as_slice(),
        _ => std::slice::from_ref(contents),
    };
    if streams.len() > 1024 {
        return Err(limit("content_stream_count").into());
    }
    let mut decoded = Vec::new();
    let mut encoded_size = 0;
    for object in streams {
        let stream = doc.dereference(object)?.1.as_stream()?;
        encoded_size += stream.content.len();
        if encoded_size > CONTENT_LIMIT {
            return Err(limit("content_byte_budget").into());
        }
        let filters = if stream.dict.has(b"Filter") {
            stream
                .filters()
                .map_err(|_| Skip("unsupported_content_filter"))?
        } else {
            Vec::new()
        };
        if stream.dict.has(b"DecodeParms") {
            return Err(Skip("unsupported_content_filter"));
        }
        let ascii85 = if filters.as_slice() == [b"ASCII85Decode".as_slice(), b"FlateDecode"] {
            // ASCII85 can expand at most fourfold. Bound that pass before inflating.
            if stream.content.len() + 3 * stream.content.iter().filter(|&&b| b == b'z').count()
                > CONTENT_LIMIT
            {
                return Err(limit("content_byte_budget").into());
            }
            Some(decode_ascii85(&stream.content)?)
        } else {
            None
        };
        if filters.is_empty() {
            decoded.extend_from_slice(&stream.content);
        } else if ascii85.is_some() || filters.as_slice() == [b"FlateDecode".as_slice()] {
            let room = CONTENT_LIMIT - decoded.len();
            let input = ascii85.as_deref().unwrap_or(&stream.content);
            let mut inflater = ZlibDecoder::new(input);
            inflater
                .by_ref()
                .take((room + 1) as u64)
                .read_to_end(&mut decoded)
                .map_err(|_| Skip("invalid_content_stream"))?;
            if decoded.len() <= CONTENT_LIMIT && inflater.total_in() != input.len() as u64 {
                return Err(Skip("invalid_content_stream"));
            }
        } else {
            return Err(Skip("unsupported_content_filter"));
        }
        if decoded.len() >= CONTENT_LIMIT {
            return Err(limit("content_byte_budget").into());
        }
        decoded.push(b'\n');
    }
    let content = Content::decode_strict(&decoded).map_err(|_| Skip("invalid_content_stream"))?;
    if content.operations.len() > OP_LIMIT {
        return Err(limit("content_operation_budget").into());
    }
    Ok(content.operations)
}

pub(super) fn decode_ascii85(input: &[u8]) -> ResultOrOriginal<Vec<u8>> {
    let input = input.trim_ascii();
    let input = input.strip_prefix(b"<~").unwrap_or(input);
    let input = input
        .strip_suffix(b"~>")
        .ok_or(Skip("invalid_content_stream"))?;
    let mut output = Vec::new();
    let mut word = 0u64;
    let mut digits = 0;
    for &byte in input.iter().filter(|b| !b.is_ascii_whitespace()) {
        if byte == b'z' && digits == 0 {
            output.extend([0; 4]);
            continue;
        }
        if !(b'!'..=b'u').contains(&byte) {
            return Err(Skip("invalid_content_stream"));
        }
        word = word * 85 + u64::from(byte - b'!');
        digits += 1;
        if digits == 5 {
            let word_bytes = u32::try_from(word)
                .map_err(|_| Skip("invalid_content_stream"))?
                .to_be_bytes();
            output.extend(word_bytes);
            word = 0;
            digits = 0;
        }
    }
    if digits == 1 {
        return Err(Skip("invalid_content_stream"));
    }
    if digits > 1 {
        for _ in digits..5 {
            word = word * 85 + 84;
        }
        let word_bytes = u32::try_from(word)
            .map_err(|_| Skip("invalid_content_stream"))?
            .to_be_bytes();
        output.extend(&word_bytes[..digits - 1]);
    }
    Ok(output)
}

#[cfg(test)]
#[test]
fn ascii85_handles_short_groups_and_rejects_overflow() {
    assert_eq!(decode_ascii85(b"<~87cURDz~>").ok(), None);
    assert_eq!(
        decode_ascii85(b"<~87cURDZ~>").ok().as_deref(),
        Some(b"Hello".as_slice())
    );
    assert_eq!(decode_ascii85(b"z~>").ok(), Some(vec![0; 4]));
    assert!(decode_ascii85(b"uuuuu~>").is_err());
}

fn owner(ranges: &[[f64; 2]], y: f64) -> usize {
    ranges.partition_point(|r| r[1] <= y).min(ranges.len() - 1)
}

#[derive(Clone, Copy)]
struct State {
    matrix: Affine,
    leading: f64,
    rise: f64,
    size: f64,
}

struct Mark {
    start: usize,
    graphics_depth: usize,
    in_text: bool,
    pages: Vec<Range<usize>>,
}

enum Selection {
    Text(usize),
    Mark(Vec<Range<usize>>),
}

impl Selection {
    fn includes(&self, index: usize) -> bool {
        match self {
            Self::Text(page) => *page == index,
            Self::Mark(ranges) => {
                let i = ranges.partition_point(|range| range.end <= index);
                ranges.get(i).is_some_and(|range| range.contains(&index))
            }
        }
    }
}

fn check_mark(op: &Operation) -> ResultOrOriginal<()> {
    let args = &op.operands;
    let valid = match args.as_slice() {
        [Object::Name(tag)] if op.operator == "BMC" => matches!(tag.as_slice(), b"P" | b"Artifact"),
        [Object::Name(tag), Object::Dictionary(props)] if op.operator == "BDC" => {
            match tag.as_slice() {
                b"P" => props.iter().all(|(k, v)| match k.as_slice() {
                    b"MCID" => v.as_i64().is_ok_and(|n| n >= 0),
                    b"Lang" => v.as_str().is_ok(),
                    _ => false,
                }),
                b"Artifact" => props.iter().all(|(k, v)| match k.as_slice() {
                    b"Type" | b"Subtype" => v.as_name().is_ok(),
                    b"Attached" => v
                        .as_array()
                        .is_ok_and(|a| a.iter().all(|n| n.as_name().is_ok())),
                    _ => false,
                }),
                _ => false,
            }
        }
        _ => false,
    };
    if !valid {
        return Err(Skip("unsupported_marked_content"));
    }
    Ok(())
}

fn numbers<const N: usize>(operands: &[Object]) -> ResultOrOriginal<[f64; N]> {
    let nums: [f64; N] = operands
        .iter()
        .map(number)
        .collect::<Option<Vec<_>>>()
        .and_then(|v| v.try_into().ok())
        .ok_or(Skip("invalid_content_operands"))?;
    if nums.iter().any(|n| !n.is_finite()) {
        return Err(Skip("invalid_content_operands"));
    }
    Ok(nums)
}

pub(super) fn split(
    doc: &Document,
    source: &SourcePage,
    operations: &[Operation],
    ranges: &[[f64; 2]],
) -> ResultOrOriginal<Vec<Vec<u8>>> {
    let all = 0..ranges.len();
    let mut selected = BTreeMap::<usize, Selection>::new();
    let resources = source
        .dictionary
        .get_deref(b"Resources", doc)
        .ok()
        .and_then(|v| v.as_dict().ok());
    let mut state = State {
        matrix: source.transform,
        leading: 0.,
        rise: 0.,
        size: 0.,
    };
    let mut graphics = Vec::new();
    let mut marks: Vec<Mark> = Vec::new();
    let mut text = None;
    let mut text_line = Affine::IDENTITY;
    let mut path_y: Option<[f64; 2]> = None;

    for (i, op) in operations.iter().enumerate() {
        let a = &op.operands;
        let mut painted = None;
        match op.operator.as_str() {
            "q" if text.is_none() && graphics.len() < 256 => graphics.push(state),
            "Q" if text.is_none() => {
                if marks
                    .last()
                    .is_some_and(|m| m.graphics_depth == graphics.len())
                {
                    return Err(Skip("unbalanced_marked_content"));
                }
                state = graphics.pop().ok_or(Skip("unbalanced_vector_content"))?;
            }
            "cm" if text.is_none() => {
                state.matrix = Affine::new(numbers(a)?)?.then(state.matrix)?
            }
            "BT" if text.is_none() => {
                text = Some(None);
                text_line = Affine::IDENTITY;
            }
            "ET" if text.is_some() => {
                if marks.last().is_some_and(|m| m.in_text) {
                    return Err(Skip("unbalanced_marked_content"));
                }
                text = None;
            }
            "Tm" => text_line = Affine::new(numbers(a)?)?,
            "Td" | "TD" | "T*" => {
                let [x, y] = if op.operator == "T*" {
                    [0., -state.leading]
                } else {
                    numbers(a)?
                };
                if op.operator == "TD" {
                    state.leading = -y;
                }
                text_line = Affine::new([1., 0., 0., 1., x, y])?.then(text_line)?;
            }
            "TL" => [state.leading] = numbers(a)?,
            "Ts" => [state.rise] = numbers(a)?,
            "Tf" => {
                let [Object::Name(_), size] = a.as_slice() else {
                    return Err(Skip("invalid_content_operands"));
                };
                [state.size] = numbers(std::slice::from_ref(size))?;
            }
            "Tr" if (0. ..=3.).contains(&numbers::<1>(a)?[0]) => (),
            "Tj" | "TJ" => {
                let block = text.as_mut().ok_or(Skip("text_outside_BT"))?;
                let [_, y] = text_line
                    .then(state.matrix)?
                    .point([0., state.rise + 0.4 * state.size])?;
                let index = owner(ranges, y);
                if block.is_some_and(|page| page != index) {
                    return Err(Skip("text_object_crosses_cut"));
                }
                *block = Some(index);
                selected.insert(i, Selection::Text(index));
                painted = Some(index..index + 1);
            }
            "BDC" | "BMC" => {
                check_mark(op)?;
                if marks.len() >= 256 {
                    return Err(Skip("marked_content_depth"));
                }
                marks.push(Mark {
                    start: i,
                    graphics_depth: graphics.len(),
                    in_text: text.is_some(),
                    pages: Vec::new(),
                });
            }
            "EMC" => {
                let mut mark = marks.pop().ok_or(Skip("unbalanced_marked_content"))?;
                if mark.graphics_depth != graphics.len()
                    || mark.in_text != text.is_some()
                    || !a.is_empty()
                {
                    return Err(Skip("unbalanced_marked_content"));
                }
                mark.pages.sort_unstable_by_key(|range| range.start);
                let mut merged: Vec<Range<usize>> = Vec::new();
                for range in mark.pages {
                    if let Some(last) = merged.last_mut().filter(|last| last.end >= range.start) {
                        last.end = last.end.max(range.end);
                    } else {
                        merged.push(range);
                    }
                }
                if let Some(parent) = marks.last_mut() {
                    parent.pages.extend(merged.iter().cloned());
                }
                selected.insert(mark.start, Selection::Mark(merged.clone()));
                selected.insert(i, Selection::Mark(merged));
            }
            "m" | "l" | "c" | "v" | "y" | "re" => {
                let points = if op.operator == "re" {
                    let [x, y, w, h] = numbers(a)?;
                    vec![[x, y], [x + w, y], [x, y + h], [x + w, y + h]]
                } else {
                    let expected = match op.operator.as_str() {
                        "c" => 6,
                        "v" | "y" => 4,
                        _ => 2,
                    };
                    if a.len() != expected {
                        return Err(Skip("invalid_content_operands"));
                    }
                    a.chunks_exact(2)
                        .map(numbers)
                        .collect::<ResultOrOriginal<_>>()?
                };
                for p in points {
                    let y = state.matrix.point(p)?[1];
                    let [lo, hi] = path_y.get_or_insert([y, y]);
                    *lo = lo.min(y);
                    *hi = hi.max(y);
                }
            }
            "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" => {
                let [lo, hi] = path_y.take().ok_or(Skip("invalid_path"))?;
                painted = Some(owner(ranges, lo - 2.)..owner(ranges, hi + 2.) + 1);
                // Path painting is clipped by the output page, irrespective of tag visibility.
            }
            "n" => path_y = None,
            "Do" => {
                let [Object::Name(name)] = a.as_slice() else {
                    return Err(Skip("invalid_content_operands"));
                };
                if !resources
                    .and_then(|r| r.get_deref(b"XObject", doc).ok())
                    .and_then(|v| v.as_dict().ok())
                    .is_some_and(|v| v.has(name))
                {
                    return Err(Skip("unsupported_vector_xobject"));
                }
                let corners = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for p in corners {
                    let y = state.matrix.point(p)?[1];
                    lo = lo.min(y);
                    hi = hi.max(y);
                }
                painted = Some(owner(ranges, lo)..owner(ranges, hi) + 1);
            }
            "h" | "W" | "W*" | "Tc" | "Tw" | "Tz" | "rg" | "RG" | "g" | "G" | "k" | "K" | "sc"
            | "SC" | "scn" | "SCN" | "cs" | "CS" | "gs" | "w" | "J" | "j" | "M" | "d" | "ri"
            | "i" => (),
            _ => return Err(Skip("unsupported_vector_operator")),
        }
        if let (Some(mark), Some(painted)) = (marks.last_mut(), painted) {
            mark.pages.push(painted);
        }
    }
    if !graphics.is_empty() || !marks.is_empty() || text.is_some() || path_y.is_some() {
        return Err(Skip("unbalanced_vector_content"));
    }
    let encoded = operations
        .iter()
        .map(|op| {
            Content {
                operations: std::slice::from_ref(op),
            }
            .encode()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut output = Vec::new();
    let mut bytes = 0;
    let [a, b, c, d, e, f] = source.transform.values();
    for index in all {
        let [top, bottom] = ranges[index];
        let width = source.width;
        let height = bottom - top;
        let mut content = format!("q\n0 0 {width:.10} {height:.10} re W n\n{a:.10} {:.10} {c:.10} {:.10} {e:.10} {:.10} cm\n", -b, -d, bottom-f).into_bytes();
        for (i, op) in encoded.iter().enumerate() {
            if selected.get(&i).is_none_or(|pages| pages.includes(index)) {
                bytes += op.len() + 1;
                if bytes > 64 * 1024 * 1024 {
                    return Err(limit("slice_content_byte_budget").into());
                }
                content.extend(op);
                content.push(b'\n');
            }
        }
        content.extend_from_slice(b"Q\n");
        output.push(content);
    }
    Ok(output)
}
