//! 受像素预算约束的按页渲染；位图编码在释放 PDFium 锁后执行。

use crate::with_raw;
use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder};
use pdfium_render::prelude::*;
use rapiddoc_core::{Error, ErrorCode, Limits};
use std::path::Path;

// PDFium public C API constants (pdfium-render does not re-export these).
const FPDFBITMAP_BGR: i32 = 2;
const FPDFBITMAP_BGRA: i32 = 4;
const FPDF_ANNOT: i32 = 0x01;
const FPDF_REVERSE_BYTE_ORDER: i32 = 0x10;
const FPDF_RENDER_LIMITEDIMAGECACHE: i32 = 0x200;

pub(crate) fn with_raster_document<T>(
    library: &Path,
    bytes: &[u8],
    run: impl FnOnce(&RasterDocument<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    // SAFETY: The source bytes outlive the document. The runtime lock remains held
    // through the callback and until the handles have been destroyed.
    with_raw(library, |api| unsafe {
        let document = crate::open_raw_document(api, bytes, None);
        if document.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法打开分页 PDF"));
        }
        run(&RasterDocument(RenderHandles {
            api,
            document,
            page: std::ptr::null_mut(),
            bitmap: std::ptr::null_mut(),
        }))
    })
}

pub(crate) struct RasterDocument<'a>(RenderHandles<'a>);

impl RasterDocument<'_> {
    pub(crate) fn page_count(&self) -> usize {
        unsafe { self.0.api.FPDF_GetPageCount(self.0.document).max(0) as usize }
    }

    pub(crate) fn with_page<T>(
        &self,
        index: usize,
        run: impl FnOnce(&RasterPage<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let page = unsafe { self.0.api.FPDF_LoadPage(self.0.document, index as i32) };
        if page.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法读取分页源页"));
        }
        run(&RasterPage(RenderHandles {
            api: self.0.api,
            document: std::ptr::null_mut(),
            page,
            bitmap: std::ptr::null_mut(),
        }))
    }
}

pub(crate) struct RasterPage<'a>(RenderHandles<'a>);

pub(crate) struct PaginationChar {
    pub code: u32,
    pub origin: [f64; 2],
    pub bounds: [f64; 4],
}

impl RasterPage<'_> {
    pub(crate) fn size(&self) -> [f64; 2] {
        unsafe {
            [
                self.0.api.FPDF_GetPageWidthF(self.0.page) as f64,
                self.0.api.FPDF_GetPageHeightF(self.0.page) as f64,
            ]
        }
    }

    pub(crate) fn object_count(&self) -> usize {
        unsafe { self.0.api.FPDFPage_CountObjects(self.0.page).max(0) as usize }
    }

    pub(crate) fn characters(&self, limit: usize) -> Result<Vec<PaginationChar>, Error> {
        let api = self.0.api;
        // The page and its text handle stay within the same runtime lock.
        unsafe {
            let text = api.FPDFText_LoadPage(self.0.page);
            if text.is_null() {
                return Err(error(
                    ErrorCode::CorruptDocument,
                    "Cannot read PDF text page",
                ));
            }
            let result = (|| {
                let count = api.FPDFText_CountChars(text);
                if count < 0 || count as usize > limit {
                    return Err(error(
                        ErrorCode::ResourceLimit,
                        "pagination_character_budget",
                    ));
                }
                let mut chars = Vec::new();
                for i in 0..count {
                    let code = api.FPDFText_GetUnicode(text, i);
                    if api.FPDFText_IsGenerated(text, i) == 1
                        || char::from_u32(code).is_some_and(char::is_whitespace)
                    {
                        continue;
                    }
                    let (mut x, mut y, mut l, mut b, mut r, mut t) = (0., 0., 0., 0., 0., 0.);
                    if api.FPDFText_GetCharOrigin(text, i, &mut x, &mut y) == 0
                        || api.FPDFText_GetCharBox(text, i, &mut l, &mut r, &mut b, &mut t) == 0
                    {
                        return Err(error(
                            ErrorCode::CorruptDocument,
                            "Cannot read character geometry",
                        ));
                    }
                    chars.push(PaginationChar {
                        code,
                        origin: [x, y],
                        bounds: [l, b, r, t],
                    });
                }
                Ok(chars)
            })();
            api.FPDFText_ClosePage(text);
            result
        }
    }

    pub(crate) fn render_rows(
        &self,
        width: usize,
        height: usize,
        top: usize,
        bottom: usize,
    ) -> Result<Vec<u8>, Error> {
        let api = self.0.api;
        let rows = bottom - top;
        let bitmap = unsafe {
            api.FPDFBitmap_CreateEx(
                width as i32,
                rows as i32,
                FPDFBITMAP_BGR,
                std::ptr::null_mut(),
                0,
            )
        };
        if bitmap.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法创建分页位图"));
        }
        let handles = RenderHandles {
            api,
            bitmap,
            document: std::ptr::null_mut(),
            page: std::ptr::null_mut(),
        };
        // Keep the full viewport size and translate its origin into the stripe.
        let pixels = unsafe {
            api.FPDFBitmap_FillRect(handles.bitmap, 0, 0, width as i32, rows as i32, 0xffffffff);
            api.FPDF_RenderPageBitmap(
                handles.bitmap,
                self.0.page,
                0,
                -(top as i32),
                width as i32,
                height as i32,
                0,
                FPDF_REVERSE_BYTE_ORDER | FPDF_RENDER_LIMITEDIMAGECACHE,
            );
            api.FPDFBitmap_GetBuffer_as_vec(handles.bitmap)
        };
        packed_rgb(pixels, width, rows)
    }
}

/// 完全自有 PNG 资产，调用方无需维护 PDFium 文档或位图句柄。
pub struct RenderedPage {
    pub width: u32,
    pub height: u32,
    pub png: Vec<u8>,
    pub scale: f64,
}

// Called under the PDFium lock. Inspect placement matrices without decoding pixels.
// A single painted rectangle may be a scan's background or border.
unsafe fn content_dpi(
    api: &dyn PdfiumLibraryBindings,
    page: FPDF_PAGE,
    base: f64,
    candidate: f64,
) -> Option<f64> {
    let mut stack = vec![(page as FPDF_PAGEOBJECT, 0, [1., 0., 0., 1., 0., 0.])];
    let mut remaining = 256;
    let mut paths = 0;
    let mut source: f64 = 0.;
    while let Some((container, depth, parent)) = stack.pop() {
        let count = if depth == 0 {
            api.FPDFPage_CountObjects(page)
        } else {
            api.FPDFFormObj_CountObjects(container)
        };
        if depth > 15 || !(0..=remaining).contains(&count) {
            return None;
        }
        remaining -= count;
        for i in 0..count {
            let obj = if depth == 0 {
                api.FPDFPage_GetObject(page, i)
            } else {
                api.FPDFFormObj_GetObject(container, i as _)
            };
            if obj.is_null() {
                return None;
            }
            match api.FPDFPageObj_GetType(obj) {
                1 => {
                    if api.FPDFTextObj_GetTextRenderMode(obj) != 3 {
                        return Some(candidate);
                    }
                }
                2 => {
                    let (mut fill, mut stroke) = (0, 0);
                    if api.FPDFPath_GetDrawMode(obj, &mut fill, &mut stroke) == 0 {
                        return None;
                    }
                    if fill != 0 || stroke != 0 {
                        paths += 1;
                        if paths > 1 || api.FPDFPath_CountSegments(obj) > 5 {
                            return Some(candidate);
                        }
                    }
                }
                kind @ (3 | 5) => {
                    let mut m: FS_MATRIX = std::mem::zeroed();
                    if api.FPDFPageObj_GetMatrix(obj, &mut m) == 0 {
                        return None;
                    }
                    let local = [m.a, m.b, m.c, m.d, m.e, m.f].map(f64::from);
                    let matrix = crate::form_structure::multiply(local, parent);
                    if kind == 5 {
                        stack.push((obj, depth + 1, matrix));
                        continue;
                    }
                    let (mut w, mut h) = (0, 0);
                    let x = matrix[0].hypot(matrix[1]);
                    let y = matrix[2].hypot(matrix[3]);
                    if api.FPDFImageObj_GetImagePixelSize(obj, &mut w, &mut h) == 0
                        || w == 0
                        || h == 0
                        || !x.is_finite()
                        || !y.is_finite()
                        || x <= 1e-6
                        || y <= 1e-6
                    {
                        return None;
                    }
                    source = source.max(w as f64 * 72. / x).max(h as f64 * 72. / y);
                }
                _ => return None,
            }
        }
    }
    Some(if source == 0. && paths > 0 {
        candidate
    } else {
        source.clamp(base, candidate)
    })
}

fn small_page_dpi(width: f64, height: f64, dpi: f64) -> f64 {
    let short = width.min(height);
    let long = width.max(height);
    if short <= 0. || dpi >= 320. {
        return dpi;
    }
    let ratio = (595.276 / short).min(841.890 / long);
    if ratio > 1.01 {
        (dpi * ratio).min(320.)
    } else {
        dpi
    }
}

/// Original public PDF API: 200 DPI by default, capped to a 3500 pixel long edge.
pub fn render_model_page(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<RenderedPage, Error> {
    render_model_page_with_pixels(
        library, bytes, page_index, dpi, max_pixels, password, limits,
    )
    .map(|(page, _)| page)
}

/// Keep the exact pre-encoding RGB buffer for the current page's layout model.
/// The public PNG asset is still encoded once with the original settings.
#[allow(clippy::too_many_arguments)]
pub fn render_model_page_with_pixels(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<(RenderedPage, Vec<u8>), Error> {
    render_pipeline_page(
        library, bytes, page_index, dpi, max_pixels, password, limits, false,
    )
}

/// A transient single-page buffer can use lossless uncompressed PNG. Never
/// use this flag for published PNGs or large multi-page render windows.
#[allow(clippy::too_many_arguments)]
pub fn render_pipeline_page(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
    transient: bool,
) -> Result<(RenderedPage, Vec<u8>), Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    let (page, pixels) = render_mode_pixels(
        library,
        bytes,
        page_index,
        dpi,
        max_pixels,
        password,
        limits,
        true,
        Some(3500.),
        std::env::var("RAPIDDOC_PDF_AUTO_UPSCALE").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        }),
        transient,
    )?;
    Ok((page, pixels))
}

/// 渲染单页为白底 RGBA PNG。dpi 为每英寸像素数，限制在 0..=1200；max_pixels 为像素总量。
pub fn render_page(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<RenderedPage, Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    render_mode(
        library, bytes, page_index, dpi, max_pixels, password, limits, false, None,
    )
}

/// 与 RGBA 渲染相同的白底像素，按旧 PIL convert("RGB") 丢弃 alpha。
pub fn render_page_rgb(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<RenderedPage, Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    render_mode(
        library, bytes, page_index, dpi, max_pixels, password, limits, true, None,
    )
}

/// 旧原生表内媒体：RGB，scale=2，长边最多3500像素。
pub fn render_table_media_page(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
) -> Result<RenderedPage, Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    render_mode(
        library,
        bytes,
        page_index,
        144.,
        max_pixels,
        password,
        limits,
        true,
        Some(3500.),
    )
}

#[allow(clippy::too_many_arguments)]
fn render_mode(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
    rgb: bool,
    max_edge: Option<f64>,
) -> Result<RenderedPage, Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    render_mode_pixels(
        library, bytes, page_index, dpi, max_pixels, password, limits, rgb, max_edge, false, false,
    )
    .map(|(page, _)| page)
}

#[allow(clippy::too_many_arguments)]
fn render_mode_pixels(
    library: &Path,
    bytes: &[u8],
    page_index: usize,
    dpi: f64,
    max_pixels: usize,
    password: Option<&str>,
    limits: &Limits,
    rgb: bool,
    max_edge: Option<f64>,
    auto_upscale: bool,
    transient: bool,
) -> Result<(RenderedPage, Vec<u8>), Error> {
    let max_pixels = rapiddoc_core::resources::limit(max_pixels);
    limits.check_input(bytes)?;
    if !dpi.is_finite() || dpi <= 0. || dpi > 1200. || max_pixels == 0 {
        return Err(error(ErrorCode::InvalidInput, "dpi 或像素预算无效"));
    }
    if password.is_some_and(|value| value.contains('\0')) {
        return Err(error(ErrorCode::InvalidInput, "密码包含NUL"));
    }
    // All handles remain under the existing process-wide PDFium lock. Use the
    // same viewport API as pypdfium2 without initializing a form-fill environment.
    let (width, height, pixels, scale) = with_raw(library, |api| unsafe {
        let mut handles = RenderHandles {
            api,
            document: crate::open_raw_document(api, bytes, password),
            page: std::ptr::null_mut(),
            bitmap: std::ptr::null_mut(),
        };
        if handles.document.is_null() {
            let code = if matches!(api.FPDF_GetLastError(), 4 | 5) {
                ErrorCode::Encrypted
            } else {
                ErrorCode::CorruptDocument
            };
            return Err(error(code, "无法打开渲染 PDF"));
        }
        let count = usize::try_from(api.FPDF_GetPageCount(handles.document))
            .map_err(|_| error(ErrorCode::CorruptDocument, "无效页数"))?;
        if count > limits.max_pages {
            return Err(error(ErrorCode::ResourceLimit, "文档页数超过限制"));
        }
        if page_index >= count {
            return Err(error(ErrorCode::InvalidInput, "渲染页号越界"));
        }
        handles.page = api.FPDF_LoadPage(handles.document, page_index as i32);
        if handles.page.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法读取渲染页"));
        }
        let page_width = api.FPDF_GetPageWidthF(handles.page) as f64;
        let page_height = api.FPDF_GetPageHeightF(handles.page) as f64;
        let dpi = if auto_upscale {
            let candidate = small_page_dpi(page_width, page_height, dpi);
            if candidate > dpi {
                content_dpi(api, handles.page, dpi, candidate).unwrap_or(dpi)
            } else {
                dpi
            }
        } else {
            dpi
        };
        let scale = max_edge.map_or(dpi / 72., |edge| {
            (dpi / 72.).min(edge / page_width.max(page_height))
        });
        let (width, height) = if max_edge.is_some() {
            ((page_width * scale).ceil(), (page_height * scale).ceil())
        } else {
            (
                (page_width * dpi / 72.).ceil(),
                (page_height * dpi / 72.).ceil(),
            )
        };
        if !width.is_finite()
            || !height.is_finite()
            || width < 1.
            || height < 1.
            || width > i32::MAX as f64
            || height > i32::MAX as f64
        {
            return Err(error(ErrorCode::ResourceLimit, "渲染尺寸无效或过大"));
        }
        let width = width as usize;
        let height = height as usize;
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| error(ErrorCode::ResourceLimit, "像素数量溢出"))?;
        let size = pixels
            .checked_mul(4)
            .ok_or_else(|| error(ErrorCode::ResourceLimit, "位图字节数溢出"))?;
        if pixels > max_pixels || size > rapiddoc_core::resources::limit(512 * 1024 * 1024) {
            return Err(error(ErrorCode::ResourceLimit, "渲染超过像素或内存预算"));
        }
        // pypdfium2's opaque default uses BGR. Rendering to BGRA and then
        // dropping alpha can change antialias rounding (and every crop name).
        handles.bitmap = api.FPDFBitmap_CreateEx(
            width as i32,
            height as i32,
            if rgb {
                FPDFBITMAP_BGR as i32
            } else {
                FPDFBITMAP_BGRA as i32
            },
            std::ptr::null_mut(),
            0,
        );
        if handles.bitmap.is_null() {
            return Err(error(ErrorCode::CorruptDocument, "无法创建渲染位图"));
        }
        api.FPDFBitmap_FillRect(
            handles.bitmap,
            0,
            0,
            width as i32,
            height as i32,
            0xffffffff,
        );
        // Matrix rendering resamples differently; enabling pdfium-render's form
        // mode selects the viewport API but also paints widgets absent in Python.
        api.FPDF_RenderPageBitmap(
            handles.bitmap,
            handles.page,
            0,
            0,
            width as i32,
            height as i32,
            0,
            (FPDF_ANNOT | FPDF_REVERSE_BYTE_ORDER) as i32,
        );
        let buffer = api.FPDFBitmap_GetBuffer_as_vec(handles.bitmap);
        let pixels = if rgb {
            // reverse_byte_order already made the BGR bitmap RGB. Retain those
            // exact bytes, removing row padding without expanding to RGBA.
            packed_rgb(buffer, width, height)?
        } else {
            let rgba = buffer;
            if rgba.len() != size {
                return Err(error(ErrorCode::CorruptDocument, "RGBA 位图长度不匹配"));
            }
            rgba
        };
        Ok((width as u32, height as u32, pixels, scale))
    })?;
    let color = if rgb {
        ExtendedColorType::Rgb8
    } else {
        ExtendedColorType::Rgba8
    };
    #[cfg(not(target_arch = "wasm32"))]
    let encode_start = std::time::Instant::now();
    #[cfg(target_arch = "wasm32")]
    let encode_start = web_time::Instant::now();
    let mut png = Vec::new();
    let encoder = if transient && pixels.len() <= 24_000_000 {
        use image::codecs::png::{CompressionType, FilterType};
        PngEncoder::new_with_quality(
            &mut png,
            CompressionType::Uncompressed,
            FilterType::NoFilter,
        )
    } else {
        PngEncoder::new(&mut png)
    };
    encoder
        .write_image(&pixels, width, height, color)
        .map_err(|value| Error {
            code: ErrorCode::InvalidInput,
            message: value.to_string(),
        })?;
    if std::env::var("RAPIDDOC_PROFILE").as_deref() == Ok("1") {
        eprintln!(
            "RAPIDDOC_PROFILE page_png_encode {}",
            encode_start.elapsed().as_secs_f64()
        );
    }
    Ok((
        RenderedPage {
            width,
            height,
            png,
            scale,
        },
        pixels,
    ))
}

struct RenderHandles<'a> {
    api: &'a dyn PdfiumLibraryBindings,
    document: FPDF_DOCUMENT,
    page: FPDF_PAGE,
    bitmap: FPDF_BITMAP,
}

impl Drop for RenderHandles<'_> {
    fn drop(&mut self) {
        // Release in dependency order before the runtime lock is released.
        unsafe {
            if !self.bitmap.is_null() {
                self.api.FPDFBitmap_Destroy(self.bitmap);
            }
            if !self.page.is_null() {
                self.api.FPDF_ClosePage(self.page);
            }
            if !self.document.is_null() {
                crate::close_raw_document(self.api, self.document);
            }
        }
    }
}

fn packed_rgb(mut bytes: Vec<u8>, width: usize, height: usize) -> Result<Vec<u8>, Error> {
    let row = width
        .checked_mul(3)
        .ok_or_else(|| error(ErrorCode::CorruptDocument, "RGB 位图长度无效"))?;
    if width == 0 || height == 0 || bytes.len() % height != 0 || bytes.len() / height < row {
        return Err(error(ErrorCode::CorruptDocument, "RGB 位图长度不匹配"));
    }
    let stride = bytes.len() / height;
    if stride != row {
        for y in 1..height {
            bytes.copy_within(y * stride..y * stride + row, y * row);
        }
        bytes.truncate(row * height);
    }
    Ok(bytes)
}

/// 构造渲染错误，资源上限与无效输入保持不同分类。
fn error(code: ErrorCode, message: &str) -> Error {
    Error {
        code,
        message: message.into(),
    }
}

#[cfg(test)]
mod api_tests {
    use super::*;
    use sha2::{Digest, Sha256};
    #[test]
    fn rgb_padding_preserves_every_channel_and_row() {
        for width in 1..=9 {
            for height in 1..=4 {
                let expected: Vec<u8> = (0..width * height)
                    .flat_map(|i| [i as u8, (i * 3 + 17) as u8, (255 - i) as u8])
                    .collect();
                for padding in 0..=7 {
                    let mut input = Vec::new();
                    for row in expected.chunks(width * 3) {
                        input.extend_from_slice(row);
                        input.extend(std::iter::repeat_n(0xee, padding));
                    }
                    assert_eq!(packed_rgb(input, width, height).unwrap(), expected);
                }
            }
        }
        assert!(packed_rgb(vec![0; 2], 1, 1).is_err());
        assert!(packed_rgb(vec![0; 7], 1, 2).is_err());
        assert!(packed_rgb(vec![], 1, 0).is_err());
        assert!(packed_rgb(vec![], usize::MAX, 1).is_err());
    }
    #[test]
    fn original_api_long_edge_pixels() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let reference: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("build/migration/api-render-caps.json")).unwrap(),
        )
        .unwrap();
        let library = root.join(".venv/Lib/site-packages/pypdfium2_raw/pdfium.dll");
        for c in reference["cases"].as_array().unwrap() {
            let bytes = std::fs::read(root.join(c["source"].as_str().unwrap())).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes)),
                c["source_sha256"].as_str().unwrap()
            );
            let rendered = render_model_page(
                &library,
                &bytes,
                c["page_index"].as_u64().unwrap() as usize,
                200.,
                16_000_000,
                None,
                &Limits::default(),
            )
            .unwrap();
            assert_eq!(
                (rendered.width, rendered.height, rendered.scale),
                (
                    c["width"].as_u64().unwrap() as u32,
                    c["height"].as_u64().unwrap() as u32,
                    c["scale"].as_f64().unwrap()
                )
            );
            let pixels = image::load_from_memory(&rendered.png)
                .unwrap()
                .into_rgb8()
                .into_raw();
            assert_eq!(
                format!("{:x}", Sha256::digest(pixels)),
                c["pixels_sha256"].as_str().unwrap(),
                "{}",
                c["source"]
            );
        }
    }
}

#[test]
fn adaptive_scan_dpi_respects_image_resolution_and_form_scale() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let library = root.join(".venv/Lib/site-packages/pypdfium2_raw/pdfium.dll");
    let bytes = include_bytes!("../../../tests/fixtures/small-page-dpi.pdf");
    for (i, expected) in [240., 320., 200., 240., 320., 200.].into_iter().enumerate() {
        let (page, _) = render_mode_pixels(
            &library,
            bytes,
            i,
            200.,
            16_000_000,
            None,
            &Limits::pdf_host(),
            true,
            Some(3500.),
            true,
            false,
        )
        .unwrap();
        assert!(
            (page.scale * 72. - expected).abs() < 1e-6,
            "page {i}: {}",
            page.scale
        );
    }
}

#[test]
fn adaptive_model_dpi_respects_aspect_and_limit() {
    assert_eq!(small_page_dpi(200., 300., 200.), 320.);
    assert_eq!(small_page_dpi(300., 200., 200.), 320.);
    assert_eq!(small_page_dpi(595., 842., 200.), 200.);
    assert_eq!(small_page_dpi(100., 1000., 200.), 200.);
    assert_eq!(small_page_dpi(100., 100., 400.), 400.);
    assert!((small_page_dpi(500., 650., 200.) - 238.1104).abs() < 1e-6);
}
