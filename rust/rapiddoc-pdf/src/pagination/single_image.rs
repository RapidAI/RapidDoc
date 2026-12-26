//! Extract opaque, full-page scans without asking PDFium to resample them.

use super::*;
use flate2::bufread::ZlibDecoder;
use image::{imageops, RgbImage};
use std::io::Read;
use turbojpeg::{Colorspace, Decompressor, PixelFormat};

const MAX_IMAGE_PIXELS: usize = 64_000_000;
pub const MAX_SOURCE_JPEG_PIXELS: usize = 256_000_000;

/// 沿 JPEG 标记段跳过变长元数据，仅接受首个图像帧为基线顺序 DCT（SOF0）。
pub fn is_baseline_jpeg(data: &[u8]) -> bool {
    if data.len() < 4 || !data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return false;
    }
    let mut offset = 2usize;
    while offset + 4 <= data.len() && data[offset] == 0xFF {
        let marker = data[offset + 1];
        if marker == 0xFF {
            offset += 1;
            continue;
        }
        if marker == 0xC0 {
            return true;
        }
        let is_metadata = matches!(marker, 0xC4 | 0xDB | 0xDD | 0xFE) || (0xE0..=0xEF).contains(&marker);
        if !is_metadata {
            return false;
        }
        let length = u16::from_be_bytes([data[offset + 2], data[offset + 3]]) as usize;
        if length < 2 {
            return false;
        }
        offset = match offset.checked_add(2 + length) {
            Some(next) => next,
            None => return false,
        };
    }
    false
}

/// 核验 64 KiB 头部是否为有效 JPEG（用于文件类型兜底识别）。
pub fn has_jpeg_header(header: &[u8]) -> bool {
    let probe = &header[..header.len().min(65_536)];
    if !probe.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return false;
    }
    Decompressor::new()
        .ok()
        .and_then(|mut dec| dec.read_header(probe).ok())
        .is_some_and(|info| info.width > 0 && info.height > 0)
}

/// 为超大基线 JPEG 选择预算内最高解码比例（1/2、1/4、1/8），返回 `(divisor, original_size)`。
pub fn jpeg_draft_divisor(
    data: &[u8],
    max_pixels: usize,
    max_source_pixels: usize,
) -> Result<(usize, Option<(usize, usize)>), Error> {
    if !is_baseline_jpeg(data) {
        return Ok((1, None));
    }
    let Ok(mut decoder) = Decompressor::new() else {
        return Ok((1, None));
    };
    let Ok(info) = decoder.read_header(data) else {
        return Ok((1, None));
    };
    let (w, h) = (info.width, info.height);
    let pixels = w
        .checked_mul(h)
        .ok_or_else(|| error(ErrorCode::ResourceLimit, "image_pixel_budget"))?;
    if pixels > max_source_pixels {
        return Err(error(ErrorCode::ResourceLimit, "image_pixel_budget"));
    }
    if pixels <= max_pixels {
        return Ok((1, None));
    }
    for divisor in [2usize, 4, 8] {
        if w.min(h) < divisor {
            break;
        }
        let sw = w.div_ceil(divisor);
        let sh = h.div_ceil(divisor);
        if sw.checked_mul(sh).is_some_and(|p| p <= max_pixels) {
            return Ok((divisor, Some((w, h))));
        }
    }
    Ok((1, None))
}

/// 使用 TurboJPEG 缩放因子在像素预算内解码超大基线 JPEG 为 RGB 像素。
pub fn decode_jpeg_rgb_within_budget(
    data: &[u8],
    max_pixels: usize,
    max_source_pixels: usize,
) -> Result<Option<(RgbImage, (usize, usize), usize)>, Error> {
    let (divisor, orig) = jpeg_draft_divisor(data, max_pixels, max_source_pixels)?;
    let mut decoder = Decompressor::new()
        .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
    let info = decoder
        .read_header(data)
        .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
    if divisor == 1 {
        let pixels = info
            .width
            .checked_mul(info.height)
            .filter(|&p| p <= max_pixels)
            .ok_or_else(|| error(ErrorCode::ResourceLimit, "image_pixel_budget"))?;
        let mut buf = vec![0u8; pixels * 3];
        decoder
            .decompress(
                data,
                turbojpeg::Image {
                    pixels: buf.as_mut_slice(),
                    width: info.width,
                    height: info.height,
                    pitch: info.width * 3,
                    format: PixelFormat::RGB,
                },
            )
            .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
        return Ok(RgbImage::from_raw(info.width as u32, info.height as u32, buf)
            .map(|img| (img, (info.width, info.height), 1)));
    }
    let scale = match divisor {
        2 => turbojpeg::ScalingFactor::ONE_HALF,
        4 => turbojpeg::ScalingFactor::ONE_QUARTER,
        8 => turbojpeg::ScalingFactor::ONE_EIGHTH,
        _ => unreachable!(),
    };
    decoder
        .set_scaling_factor(scale)
        .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
    let scaled = info.scaled(scale);
    let pixels = scaled
        .width
        .checked_mul(scaled.height)
        .filter(|&p| p <= max_pixels)
        .ok_or_else(|| error(ErrorCode::ResourceLimit, "image_pixel_budget"))?;
    let mut buf = vec![0u8; pixels * 3];
    decoder
        .decompress(
            data,
            turbojpeg::Image {
                pixels: buf.as_mut_slice(),
                width: scaled.width,
                height: scaled.height,
                pitch: scaled.width * 3,
                format: PixelFormat::RGB,
            },
        )
        .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
    let orig_size = orig.unwrap_or((info.width, info.height));
    Ok(RgbImage::from_raw(scaled.width as u32, scaled.height as u32, buf)
        .map(|img| (img, orig_size, divisor)))
}

pub(super) fn prepare(
    doc: &Document,
    source: &SourcePage,
    links: &[Link],
    options: &LongPagePaginationOptions,
    remaining: usize,
    pixels_left: &mut usize,
) -> ResultOrOriginal<Option<Vec<Slice>>> {
    let Some((stream, rotation)) = candidate(doc, source)? else {
        return Ok(None);
    };
    let Some(image) = decode_image(stream, *pixels_left)? else {
        return Ok(None);
    };
    let image = match rotation {
        90 => imageops::rotate90(&image),
        180 => imageops::rotate180(&image),
        270 => imageops::rotate270(&image),
        _ => image,
    };
    let width = image.width() as usize;
    let height = image.height() as usize;
    if !close_ratio(width as f64 / height as f64, source.width / source.height) {
        return Ok(None);
    }
    let target = width as f64 * options.target_aspect_ratio;
    if remaining < 2 || height as f64 > 1.5 * target * remaining as f64 {
        return Err(limit("output_page_budget").into());
    }
    *pixels_left -= width * height;
    let row_bytes = width * 3;
    let bytes = image.as_raw();
    let mut occupied: Vec<_> = bytes
        .chunks_exact(row_bytes)
        .map(|row| row.iter().any(|&v| v < 246))
        .collect();
    let row_scale = source.height / height as f64;
    for link in links {
        let [_, top, _, bottom] = link.rect;
        if bottom > 0. && top < source.height {
            let start = ((top / row_scale).floor() as usize).min(height);
            let end = ((bottom / row_scale).ceil() as usize).min(height);
            occupied[start..end].fill(true);
        }
    }
    let cuts = plan_cuts(&occupied, target, remaining)?;
    let slices = cuts
        .windows(2)
        .map(|cut| {
            let [start, end] = [cut[0], cut[1]];
            let bottom = if end == height {
                source.height
            } else {
                end as f64 * row_scale
            };
            let mut writer = ZlibEncoder::new(Vec::new(), Compression::fast());
            writer
                .write_all(&bytes[start * row_bytes..end * row_bytes])
                .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
            let encoded = writer
                .finish()
                .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
            Ok(Slice {
                width,
                rows: end - start,
                range: [start as f64 * row_scale, bottom],
                encoded,
            })
        })
        .collect::<ResultOrOriginal<_>>()?;
    Ok(Some(slices))
}

fn candidate<'a>(
    doc: &'a Document,
    source: &'a SourcePage,
) -> ResultOrOriginal<Option<(&'a Stream, i64)>> {
    let page = &source.dictionary;
    if has_any(page, &[b"StructParent", b"StructParents", b"Group"]) {
        return Ok(None);
    }
    let Some(resources) = page
        .get_deref(b"Resources", doc)
        .ok()
        .and_then(|v| v.as_dict().ok())
    else {
        return Ok(None);
    };
    if let Ok(colors) = resources.get(b"ColorSpace") {
        // A default device color substitution can change the interpretation of the source values.
        if doc
            .dereference(colors)?
            .1
            .as_dict()
            .map_or(true, |dict| has_any(dict, &[b"DefaultRGB", b"DefaultGray"]))
        {
            return Ok(None);
        }
    }
    let Some(images) = resources
        .get_deref(b"XObject", doc)
        .ok()
        .and_then(|v| v.as_dict().ok())
    else {
        return Ok(None);
    };
    if images.len() != 1 {
        return Ok(None);
    }
    let Some((name, object)) = images.iter().next() else {
        return Ok(None);
    };
    let Some(stream) = doc.dereference(object)?.1.as_stream().ok() else {
        return Ok(None);
    };
    let image = &stream.dict;
    if image.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Image")
        || image.get(b"BitsPerComponent").and_then(Object::as_i64).ok() != Some(8)
        || has_any(
            image,
            &[
                b"Mask",
                b"SMask",
                b"SMaskInData",
                b"ImageMask",
                b"Decode",
                b"DecodeParms",
                b"OC",
                b"Intent",
                b"Interpolate",
                b"Alternates",
                b"OPI",
            ],
        )
    {
        return Ok(None);
    }
    let media = read_rect(page.get_deref(b"MediaBox", doc)?)?;
    if let Ok(crop) = page.get_deref(b"CropBox", doc) {
        if read_rect(crop)? != media {
            return Ok(None);
        }
    }
    let [left, bottom, right, top]: [f64; 4] = media.into();
    let Some([width, height]) = image_size(stream) else {
        return Ok(None);
    };
    if !close_ratio(
        width as f64 / height as f64,
        (right - left) / (top - bottom),
    ) {
        return Ok(None);
    }
    let operations = match vector::read_content_operations(doc, page) {
        Ok(operations) => operations,
        Err(Skip(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut ops = operations.as_slice();
    if ops.len() == 9
        && ops[..5]
            .iter()
            .map(|op| op.operator.as_str())
            .eq(["cm", "BT", "Tf", "TL", "ET"])
        && ops[0]
            .operands
            .iter()
            .map(number)
            .eq([1., 0., 0., 1., 0., 0.].map(Some))
    {
        ops = &ops[5..];
    }
    if !ops
        .iter()
        .map(|op| op.operator.as_str())
        .eq(["q", "cm", "Do", "Q"])
        || !ops[0].operands.is_empty()
        || !ops[3].operands.is_empty()
        || !matches!(ops[2].operands.as_slice(), [Object::Name(used)] if used == name)
    {
        return Ok(None);
    }
    let expected = [right - left, 0., 0., top - bottom, left, bottom];
    if ops[1].operands.len() != expected.len()
        || !ops[1]
            .operands
            .iter()
            .zip(expected)
            .enumerate()
            .all(|(i, (value, expected))| {
                number(value).is_some_and(|value| {
                    if matches!(i, 1 | 2) {
                        value == 0.
                    } else {
                        (value - expected).abs() <= 0.001
                    }
                })
            })
    {
        return Ok(None);
    }
    let rotation = page
        .get_deref(b"Rotate", doc)
        .and_then(Object::as_i64)
        .unwrap_or(0)
        .rem_euclid(360);
    Ok(Some((stream, rotation)))
}

fn close_ratio(a: f64, b: f64) -> bool {
    (a - b).abs() <= a.abs().max(b.abs()) * 1e-5
}

fn image_size(stream: &Stream) -> Option<[usize; 2]> {
    let dimension = |key| {
        usize::try_from(stream.dict.get(key).ok()?.as_i64().ok()?)
            .ok()
            .filter(|&n| n > 0)
    };
    Some([dimension(b"Width")?, dimension(b"Height")?])
}

fn decode_image(stream: &Stream, pixel_budget: usize) -> ResultOrOriginal<Option<RgbImage>> {
    let channels = match stream
        .dict
        .get(b"ColorSpace")
        .and_then(Object::as_name)
        .ok()
    {
        Some(b"DeviceRGB") => 3,
        Some(b"DeviceGray") => 1,
        _ => return Ok(None),
    };
    let Some([width, height]) = image_size(stream) else {
        return Ok(None);
    };
    let filters = if stream.dict.has(b"Filter") {
        match stream.filters() {
            Ok(filters) => filters,
            Err(_) => return Ok(None),
        }
    } else {
        Vec::new()
    };
    let (ascii85, compression) = match filters.as_slice() {
        [] => (false, None),
        [filter @ (b"FlateDecode" | b"DCTDecode")] => (false, Some(*filter)),
        [b"ASCII85Decode", filter @ (b"FlateDecode" | b"DCTDecode")] => (true, Some(*filter)),
        _ => return Ok(None),
    };
    let pixels = width
        .checked_mul(height)
        .filter(|&n| n <= MAX_IMAGE_PIXELS.min(pixel_budget))
        .ok_or_else(|| limit("image_pixel_budget"))?;
    let expected = pixels * channels;
    let mut payload = Cow::Borrowed(stream.content.as_slice());
    if ascii85 {
        if payload.len() + 3 * payload.iter().filter(|&&b| b == b'z').count()
            > expected + 1024 * 1024
        {
            return Err(limit("ascii85_image_byte_budget").into());
        }
        payload = Cow::Owned(vector::decode_ascii85(&payload)?);
    }
    let decoded = match compression {
        Some(b"DCTDecode") => {
            let Some(bytes) = decode_jpeg(&payload, width, height, channels) else {
                return Ok(None);
            };
            bytes
        }
        Some(b"FlateDecode") => {
            let mut out = Vec::new();
            let mut inflater = ZlibDecoder::new(payload.as_ref());
            if inflater
                .by_ref()
                .take((expected + 1) as u64)
                .read_to_end(&mut out)
                .is_err()
                || inflater.total_in() != payload.len() as u64
            {
                return Err(Skip("invalid_image_stream"));
            }
            out
        }
        None => {
            if payload.len() != expected {
                return Err(Skip("invalid_image_stream"));
            }
            payload.into_owned()
        }
        _ => unreachable!("filters were checked above"),
    };
    if decoded.len() != expected {
        return Err(Skip("invalid_image_stream"));
    }
    let rgb = if channels == 1 {
        decoded.into_iter().flat_map(|gray| [gray; 3]).collect()
    } else {
        decoded
    };
    Ok(RgbImage::from_raw(width as u32, height as u32, rgb))
}

fn decode_jpeg(data: &[u8], width: usize, height: usize, channels: usize) -> Option<Vec<u8>> {
    if [b"ICC_PROFILE\0".as_slice(), b"Exif\0\0"]
        .iter()
        .any(|signature| {
            data.windows(signature.len())
                .any(|window| window == *signature)
        })
    {
        return None;
    }
    let mut decoder = Decompressor::new().ok()?;
    let info = decoder.read_header(data).ok()?;
    let format = match (channels, info.colorspace) {
        (1, Colorspace::Gray) => PixelFormat::GRAY,
        (3, Colorspace::RGB | Colorspace::YCbCr) => PixelFormat::RGB,
        _ => return None,
    };
    if (info.width, info.height) != (width, height) {
        return None;
    }
    let mut pixels = vec![0; width * height * channels];
    decoder
        .decompress(
            data,
            turbojpeg::Image {
                pixels: pixels.as_mut_slice(),
                width,
                height,
                pitch: width * channels,
                format,
            },
        )
        .ok()?;
    Some(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 60;
    const HEIGHT: usize = 420;

    fn samples(channels: usize) -> Vec<u8> {
        let mut bytes = vec![255; WIDTH * HEIGHT * channels];
        for y in [24, 142, 257, 378] {
            let start = (y * WIDTH + 5) * channels;
            bytes[start..start + 30 * channels].fill(y as u8);
        }
        bytes
    }

    fn source(mut image: Stream, rotation: i64, overlay: &str) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        image.dict.set("Subtype", "Image");
        image.dict.set("Type", "XObject");
        image.dict.set("BitsPerComponent", 8);
        image.dict.set("Width", WIDTH as i64);
        image.dict.set("Height", HEIGHT as i64);
        let image = doc.add_object(image);
        let root = doc.new_object_id();
        let commands = format!("q\n30 0 0 210 0 0 cm\n/scan Do\nQ\n{overlay}");
        let contents = doc.add_object(Stream::new(Dictionary::new(), commands.into_bytes()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => root, "Rotate" => rotation, "Contents" => contents,
            "MediaBox" => vec![0.into(), 0.into(), 30.into(), 210.into()],
            "Resources" => dictionary! {"XObject" => dictionary! {"scan" => image}},
        });
        doc.set_object(
            root,
            dictionary! {"Type"=>"Pages", "Count"=>1, "Kids"=>vec![page.into()]},
        );
        let catalog = doc.add_object(dictionary! {"Type"=>"Catalog", "Pages"=>root});
        doc.trailer.set("Root", catalog);
        let mut output = Vec::new();
        doc.save_to(&mut output).unwrap();
        output
    }

    #[test]
    fn auto_keeps_rgb_and_rotated_grayscale_pixels_and_page_coordinates() {
        let library = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.venv/Lib/site-packages/pypdfium2_raw/pdfium.dll");
        let options = LongPagePaginationOptions {
            strategy: LongPageStrategy::Auto,
            ..Default::default()
        };
        for (channels, colors, rotation) in [(3, "DeviceRGB", 0), (1, "DeviceGray", 180)] {
            let original = samples(channels);
            let mut image = Stream::new(dictionary! {"ColorSpace"=>colors}, original.clone());
            image.compress().unwrap();
            let bytes = source(image, rotation, "");
            let result =
                paginate_long_page_pdf(&library, &bytes, &options, &Limits::default()).unwrap();
            assert!(result.prepared(), "{:?}", result.reason);
            assert_eq!(
                result.page_mappings.first().unwrap().source_y_range_pt[0],
                0.
            );
            assert_eq!(
                result.page_mappings.last().unwrap().source_y_range_pt[1],
                210.
            );
            assert!(result
                .page_mappings
                .windows(2)
                .all(|m| m[0].source_y_range_pt[1] == m[1].source_y_range_pt[0]));
            assert!(result
                .page_mappings
                .iter()
                .all(|m| m.strategy == PaginationStrategy::ExtractImage));
            let output = Document::load_mem(&result.pdf_bytes).unwrap();
            let mut rgb = Vec::new();
            for id in output.page_iter() {
                let page = output.get_dictionary(id).unwrap();
                let resources = page
                    .get_deref(b"Resources", &output)
                    .unwrap()
                    .as_dict()
                    .unwrap();
                let objects = resources
                    .get_deref(b"XObject", &output)
                    .unwrap()
                    .as_dict()
                    .unwrap();
                let image = objects
                    .get_deref(b"image", &output)
                    .unwrap()
                    .as_stream()
                    .unwrap();
                assert_eq!(
                    image.dict.get(b"Width").unwrap().as_i64().unwrap(),
                    WIDTH as i64
                );
                rgb.extend(image.decompressed_content().unwrap());
            }
            let expected = if channels == 1 {
                original.into_iter().rev().flat_map(|v| [v; 3]).collect()
            } else {
                original
            };
            assert_eq!(rgb, expected);
        }
    }

    #[test]
    fn color_masks_and_content_overlays_disqualify_extraction() {
        for extra in ["mask", "overlay"] {
            let mut image = Stream::new(dictionary! {"ColorSpace"=>"DeviceRGB"}, samples(3));
            let overlay = if extra == "mask" {
                image.dict.set("Mask", Object::Array(vec![0.into(); 6]));
                ""
            } else {
                "BT (Overlay) Tj ET"
            };
            let bytes = source(image, 0, overlay);
            let doc = Document::load_mem(&bytes).unwrap();
            let page = SourcePage::read(&doc, doc.page_iter().next().unwrap())
                .ok()
                .unwrap();
            assert!(candidate(&doc, &page).ok().unwrap().is_none());
        }
    }
}
