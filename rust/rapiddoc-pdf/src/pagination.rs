//! Explicit long-page pagination.

use crate::render::{with_raster_document, RasterPage};
use flate2::{write::ZlibEncoder, Compression};
use lopdf::{decode_text_string, dictionary, Dictionary, Document, Object, ObjectId, Stream};
use rapiddoc_core::geometry::{intersect, page_transform, Affine};
use rapiddoc_core::{Error, ErrorCode, Limits, Rect};
use serde::Serialize;
use std::{borrow::Cow, collections::HashSet, io::Write, path::Path};
mod vector;
mod single_image;
pub mod wide_folds;

pub use single_image::{
    decode_jpeg_rgb_within_budget, has_jpeg_header, is_baseline_jpeg, jpeg_draft_divisor,
    MAX_SOURCE_JPEG_PIXELS,
};
pub use wide_folds::find_wide_folds;

const MAX_WIDTH: f64 = 1440.;
const MAX_PIXELS: usize = 100_000_000;
const STRIPE_ROWS: usize = 1024;
const GUARD_ROWS: usize = 2;
const INHERITED: [&[u8]; 4] = [b"Resources", b"MediaBox", b"CropBox", b"Rotate"];

#[derive(Clone, Debug)]
pub struct RasterPaginationOptions {
    pub dpi: f64,
    pub target_aspect_ratio: f64,
    pub max_pages: usize,
}

impl Default for RasterPaginationOptions {
    fn default() -> Self {
        Self {
            dpi: 144.,
            target_aspect_ratio: std::f64::consts::SQRT_2,
            max_pages: 128,
        }
    }
}

/// Strategy requested by the caller. Page mappings record the strategy actually used.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LongPageStrategy {
    /// Require verified vector slices, keeping the original PDF on failure.
    #[default]
    Vector,
    /// Extract eligible full-page images, try vectors on other long pages, and
    /// retry those other pages with raster pagination if necessary.
    Auto,
    /// Render eligible long pages as lossless image slices.
    Raster,
}

#[derive(Clone, Debug)]
pub struct LongPagePaginationOptions {
    pub strategy: LongPageStrategy,
    pub dpi: f64,
    pub target_aspect_ratio: f64,
    pub max_pages: usize,
}

impl Default for LongPagePaginationOptions {
    fn default() -> Self {
        Self::from_legacy(
            &RasterPaginationOptions::default(),
            LongPageStrategy::default(),
        )
    }
}

impl LongPagePaginationOptions {
    fn from_legacy(options: &RasterPaginationOptions, strategy: LongPageStrategy) -> Self {
        Self {
            strategy,
            dpi: options.dpi,
            target_aspect_ratio: options.target_aspect_ratio,
            max_pages: options.max_pages,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PaginationStrategy {
    Passthrough,
    RenderPage,
    VectorSplit,
    ExtractImage,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PagePaginationMapping {
    pub output_page_index: usize,
    pub source_page_index: usize,
    /// Top-down points in the visible source page, before pagination.
    pub source_y_range_pt: [f64; 2],
    pub strategy: PaginationStrategy,
}

#[derive(Debug)]
pub struct PreparedLongPagePdf<'a> {
    pub pdf_bytes: Cow<'a, [u8]>,
    pub page_mappings: Vec<PagePaginationMapping>,
    pub reason: Option<&'static str>,
    pub omitted_links: usize,
}

impl PreparedLongPagePdf<'_> {
    pub fn prepared(&self) -> bool {
        self.reason.is_none()
    }
}

/// Compatibility wrapper for raster pagination. New callers can use [paginate_long_page_pdf].
pub fn prepare_long_page_pdf<'a>(
    library: &Path,
    bytes: &'a [u8],
    options: &RasterPaginationOptions,
    limits: &Limits,
) -> Result<PreparedLongPagePdf<'a>, Error> {
    paginate_long_page_pdf(
        library,
        bytes,
        &LongPagePaginationOptions::from_legacy(options, LongPageStrategy::Raster),
        limits,
    )
}

/// Compatibility wrapper for vector pagination. New callers can use [paginate_long_page_pdf].
pub fn prepare_vector_long_page_pdf<'a>(
    library: &Path,
    bytes: &'a [u8],
    options: &RasterPaginationOptions,
    limits: &Limits,
) -> Result<PreparedLongPagePdf<'a>, Error> {
    paginate_long_page_pdf(
        library,
        bytes,
        &LongPagePaginationOptions::from_legacy(options, LongPageStrategy::Vector),
        limits,
    )
}

/// Prepare long PDF pages for parsing. DPI governs the whitespace scan and,
/// for raster output, the slice resolution. Unsupported inputs return their
/// original bytes with a reason. Invalid inputs and resource limits are errors.
pub fn paginate_long_page_pdf<'a>(
    library: &Path,
    bytes: &'a [u8],
    options: &LongPagePaginationOptions,
    limits: &Limits,
) -> Result<PreparedLongPagePdf<'a>, Error> {
    limits.check_input(bytes)?;
    if !bytes.starts_with(b"%PDF-") {
        return Err(error(ErrorCode::InvalidInput, "Expected PDF bytes"));
    }
    if !options.dpi.is_finite()
        || options.dpi <= 0.
        || !options.target_aspect_ratio.is_finite()
        || options.target_aspect_ratio <= 0.
        || options.max_pages < 2
    {
        return Err(error(
            ErrorCode::InvalidInput,
            "Invalid PDF pagination options",
        ));
    }
    let mut originals = Vec::new();
    let strategy = match options.strategy {
        LongPageStrategy::Raster => PaginationStrategy::RenderPage,
        LongPageStrategy::Auto | LongPageStrategy::Vector => PaginationStrategy::VectorSplit,
    };
    let result = prepare(library, bytes, options, limits, strategy, &mut originals);
    let result = match result {
        Err(PaginationError::VectorFallback(_)) if options.strategy == LongPageStrategy::Auto => {
            prepare(
                library,
                bytes,
                options,
                limits,
                PaginationStrategy::RenderPage,
                &mut originals,
            )
        }
        result => result,
    };
    match result {
        Ok(prepared) => Ok(prepared),
        Err(PaginationError::Skip(reason) | PaginationError::VectorFallback(reason)) => {
            Ok(PreparedLongPagePdf {
                pdf_bytes: Cow::Borrowed(bytes),
                page_mappings: originals,
                reason: Some(reason),
                omitted_links: 0,
            })
        }
        Err(PaginationError::Fatal(err)) => Err(err),
    }
}

enum PaginationError {
    Skip(&'static str),
    VectorFallback(&'static str),
    Fatal(Error),
}

impl PaginationError {
    fn from_vector(error: Self) -> Self {
        match error {
            Self::Skip(reason) => Self::VectorFallback(reason),
            other => other,
        }
    }
}

impl From<Error> for PaginationError {
    fn from(error: Error) -> Self {
        Self::Fatal(error)
    }
}

impl From<lopdf::Error> for PaginationError {
    fn from(error: lopdf::Error) -> Self {
        Self::Fatal(Error {
            code: ErrorCode::CorruptDocument,
            message: error.to_string(),
        })
    }
}

type ResultOrOriginal<T> = Result<T, PaginationError>;
use PaginationError::Skip;

struct Link {
    rect: [f64; 4],
    uri: Object,
    flags: i64,
}

struct SourcePage {
    dictionary: Dictionary,
    width: f64,
    height: f64,
    transform: Affine,
}

impl SourcePage {
    fn read(doc: &Document, id: ObjectId) -> ResultOrOriginal<Self> {
        let mut parent = doc.get_dictionary(id)?;
        let mut dictionary = parent.clone();
        // Materialize the four inheritable keys before flattening the page tree.
        for depth in 0..=128 {
            for key in INHERITED {
                if !dictionary.has(key) {
                    if let Ok(value) = parent.get(key) {
                        dictionary.set(key, value.clone());
                    }
                }
            }
            let Ok(id) = parent.get(b"Parent") else { break };
            if depth == 128 {
                return Err(Skip("unsupported_page_structure"));
            }
            parent = doc.get_dictionary(id.as_reference()?)?;
        }
        let media = read_rect(dictionary.get_deref(b"MediaBox", doc)?)?;
        let crop = match dictionary.get(b"CropBox") {
            Ok(crop) => intersect(media, read_rect(doc.dereference(crop)?.1)?)
                .map_err(|_| Skip("page_geometry"))?,
            Err(_) => media,
        };
        let rotation = if dictionary.has(b"Rotate") {
            dictionary
                .get_deref(b"Rotate", doc)?
                .as_i64()?
                .rem_euclid(360) as u16
        } else {
            0
        };
        let transform = page_transform(crop, rotation).map_err(|_| Skip("page_geometry"))?;
        let [left, top, right, bottom]: [f64; 4] = transform.rect(crop)?.into();
        Ok(Self {
            dictionary,
            width: right - left,
            height: bottom - top,
            transform,
        })
    }

    fn links(&self, doc: &Document, limits: &Limits) -> ResultOrOriginal<(Vec<Link>, usize)> {
        if !self.dictionary.has(b"Annots") {
            return Ok((Vec::new(), 0));
        }
        let annotations = self.dictionary.get_deref(b"Annots", doc)?.as_array()?;
        if annotations.len() > limits.max_links_per_page {
            return Err(limit("annotation_budget").into());
        }
        let mut links = Vec::new();
        let mut omitted = 0;
        for reference in annotations {
            let annot = doc.dereference(reference)?.1.as_dict()?;
            let action = annot.get_deref(b"A", doc).and_then(Object::as_dict);
            let border = annot.get_deref(b"Border", doc).and_then(Object::as_array);
            if annot.get(b"Subtype").and_then(Object::as_name).ok() != Some(b"Link")
                || has_any(annot, &[b"AP", b"BS", b"QuadPoints", b"AA", b"Dest", b"OC"])
                || !border.is_ok_and(|v| v.len() == 3 && v.iter().all(|n| number(n) == Some(0.)))
            {
                return Err(Skip("unsupported_annotation"));
            }
            let action = action.map_err(|_| Skip("unsupported_annotation"))?;
            if action.get(b"S").and_then(Object::as_name).ok() != Some(b"URI") {
                return Err(Skip("unsupported_annotation"));
            }
            let uri = action.get_deref(b"URI", doc);
            let is_external = uri
                .as_ref()
                .ok()
                .and_then(|value| decode_text_string(value).ok())
                .is_some_and(|target| {
                    target.split_once(':').is_some_and(|(scheme, _)| {
                        ["http", "https", "mailto", "tel"]
                            .iter()
                            .any(|known| scheme.eq_ignore_ascii_case(known))
                    })
                });
            if action.has(b"Next") || !is_external {
                omitted += 1;
                continue;
            }
            let rect = self
                .transform
                .rect(read_rect(annot.get_deref(b"Rect", doc)?)?)?
                .into();
            let flags = annot.get(b"F").and_then(Object::as_i64).unwrap_or(0);
            links.push(Link {
                rect,
                uri: uri?.clone(),
                flags,
            });
        }
        Ok((links, omitted))
    }
}

fn prepare<'a>(
    library: &Path,
    bytes: &'a [u8],
    options: &LongPagePaginationOptions,
    limits: &Limits,
    strategy: PaginationStrategy,
    originals: &mut Vec<PagePaginationMapping>,
) -> ResultOrOriginal<PreparedLongPagePdf<'a>> {
    let mut doc = match Document::load_mem(bytes) {
        Err(lopdf::Error::Decryption(_)) => return Err(Skip("encrypted_pdf")),
        result => result?,
    };
    if doc.is_encrypted() || doc.was_encrypted() {
        return Err(Skip("encrypted_pdf"));
    }
    let pages: Vec<_> = doc
        .page_iter()
        .take(limits.max_pages.saturating_add(1))
        .collect();
    if pages.len() > limits.max_pages {
        return Err(limit("source_page_budget").into());
    }
    if pages.iter().collect::<HashSet<_>>().len() != pages.len() {
        return Err(Skip("unsupported_page_structure"));
    }
    let sources: Vec<_> = pages
        .iter()
        .map(|&id| SourcePage::read(&doc, id))
        .collect::<ResultOrOriginal<_>>()?;
    *originals = sources
        .iter()
        .enumerate()
        .map(|(i, page)| mapping(i, i, [0., page.height], PaginationStrategy::Passthrough))
        .collect();
    let is_long = |page: &SourcePage| {
        page.height > 1.5 * page.width * options.target_aspect_ratio
            && page
                .dictionary
                .get(b"DocVortexFoldPanel")
                .and_then(Object::as_i64)
                .ok()
                != Some(1)
    };
    if !sources.iter().any(is_long) {
        return Err(Skip("not_long"));
    }
    let catalog = doc.catalog()?;
    if has_any(
        catalog,
        &[
            b"AcroForm",
            b"OCProperties",
            b"StructTreeRoot",
            b"Outlines",
            b"Names",
            b"Dests",
            b"OpenAction",
            b"AA",
            b"PageLabels",
            b"Perms",
            b"Threads",
        ],
    ) {
        return Err(Skip("unsupported_document_structure"));
    }
    let root = catalog.get(b"Pages")?.as_reference()?;
    let links: Vec<_> = sources
        .iter()
        .map(|page| {
            let dict = &page.dictionary;
            if has_any(dict, &[b"AA", b"VP"])
                || (dict.has(b"UserUnit")
                    && dict.get_deref(b"UserUnit", &doc).ok().and_then(number) != Some(1.))
            {
                return Err(Skip("unsupported_page_structure"));
            }
            page.links(&doc, limits)
        })
        .collect::<ResultOrOriginal<_>>()?;
    let max_pages = options.max_pages.min(limits.max_pages);
    if sources.len() >= max_pages {
        return Err(limit("output_page_budget").into());
    }

    let mut mappings = Vec::new();
    let mut kids = Vec::new();
    let mut omitted_links = 0;
    let mut pixels_left = MAX_PIXELS;
    let mut vector_checks = Vec::new();
    let mut vector_bytes = 0usize;
    // Preserve the explicit fallback result through the shared PDFium lock.
    with_raster_document(library, bytes, |native| {
        Ok((|| -> ResultOrOriginal<()> {
            if native.page_count() != sources.len() {
                return Err(Skip("page_tree_mismatch"));
            }
            for (index, (mut source, (links, omitted))) in
                sources.into_iter().zip(links).enumerate()
            {
                let output_index = mappings.len();
                if !is_long(&source) {
                    source.dictionary.set("Parent", root);
                    doc.set_object(pages[index], source.dictionary);
                    kids.push(pages[index].into());
                    mappings.push(mapping(
                        output_index,
                        index,
                        [0., source.height],
                        PaginationStrategy::Passthrough,
                    ));
                    continue;
                }
                let remaining = max_pages - mappings.len() - (pages.len() - index - 1);
                let extracted = if options.strategy == LongPageStrategy::Auto {
                    single_image::prepare(
                        &doc,
                        &source,
                        &links,
                        options,
                        remaining,
                        &mut pixels_left,
                    )?
                } else {
                    None
                };
                if extracted.is_none() && strategy == PaginationStrategy::VectorSplit {
                    let operations = vector::read_operations(&doc, &source)
                        .map_err(PaginationError::from_vector)?;
                    let (ranges, checks) = native
                        .with_page(index, |page| {
                            Ok(vector::plan(
                                page,
                                &source,
                                &links,
                                options,
                                limits,
                                remaining,
                                &mut pixels_left,
                            ))
                        })?
                        .map_err(PaginationError::from_vector)?;
                    let slices = vector::split(&doc, &source, &operations, &ranges)
                        .map_err(PaginationError::from_vector)?;
                    for ((range, content), check) in ranges.into_iter().zip(slices).zip(checks) {
                        vector_bytes += content.len();
                        if vector_bytes > limits.max_input_bytes {
                            return Err(limit("slice_content_byte_budget").into());
                        }
                        let mut stream = Stream::new(Dictionary::new(), content);
                        stream.compress()?;
                        let contents = doc.add_object(stream);
                        let resources = source
                            .dictionary
                            .get(b"Resources")
                            .cloned()
                            .unwrap_or_else(|_| Dictionary::new().into());
                        let id = write_page(
                            &mut doc,
                            root,
                            source.width,
                            range,
                            contents,
                            resources,
                            &links,
                        );
                        vector_checks.push((mappings.len(), range, source.width, check));
                        kids.push(id.into());
                        mappings.push(mapping(mappings.len(), index, range, strategy));
                    }
                    omitted_links += omitted;
                    continue;
                }
                let (slices, image_strategy) = if let Some(slices) = extracted {
                    (slices, PaginationStrategy::ExtractImage)
                } else {
                    let slices = native.with_page(index, |page| {
                        Ok(render_slices(
                            page,
                            &source,
                            &links,
                            options,
                            limits,
                            remaining,
                            &mut pixels_left,
                        ))
                    })??;
                    (slices, PaginationStrategy::RenderPage)
                };
                for slice in slices {
                    let range = slice.range;
                    let id = write_slice(&mut doc, root, source.width, slice, &links);
                    kids.push(id.into());
                    mappings.push(mapping(mappings.len(), index, range, image_strategy));
                }
                omitted_links += omitted;
            }
            Ok(())
        })())
    })??;
    doc.set_object(root, dictionary! { "Type" => "Pages", "Count" => kids.len() as i64, "Kids" => Object::Array(kids) });
    doc.prune_objects();
    let mut output = Vec::new();
    doc.save_to(&mut output)
        .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
    if output.len() > limits.max_input_bytes {
        return Err(limit("output_byte_budget").into());
    }
    if !vector_checks.is_empty() {
        vector::verify(library, &output, mappings.len(), &vector_checks, limits)
            .map_err(PaginationError::from_vector)?;
    }
    Ok(PreparedLongPagePdf {
        pdf_bytes: Cow::Owned(output),
        page_mappings: mappings,
        reason: None,
        omitted_links,
    })
}

struct Slice {
    width: usize,
    rows: usize,
    range: [f64; 2],
    encoded: Vec<u8>,
}

fn render_slices(
    page: &RasterPage<'_>,
    source: &SourcePage,
    links: &[Link],
    options: &LongPagePaginationOptions,
    limits: &Limits,
    remaining: usize,
    pixels_left: &mut usize,
) -> ResultOrOriginal<Vec<Slice>> {
    let (width, height, scale, cuts) = find_raster_cuts(
        page,
        source,
        links,
        options,
        limits,
        remaining,
        pixels_left,
        &[],
    )?;
    cuts.windows(2)
        .map(|cut| {
            let [start, end] = [cut[0], cut[1]];
            let range = range_points(start, end, scale, height, source.height);
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
            visit_stripes(page, width, height, start, end, |_, rows| {
                encoder
                    .write_all(rows)
                    .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))
            })?;
            let encoded = encoder
                .finish()
                .map_err(|e| error(ErrorCode::CorruptDocument, &e.to_string()))?;
            Ok(Slice {
                width,
                rows: end - start,
                range,
                encoded,
            })
        })
        .collect()
}

fn range_points(
    start: usize,
    end: usize,
    scale: f64,
    height: usize,
    source_height: f64,
) -> [f64; 2] {
    [
        start as f64 / scale,
        if end == height {
            source_height
        } else {
            end as f64 / scale
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn find_raster_cuts(
    page: &RasterPage<'_>,
    source: &SourcePage,
    links: &[Link],
    options: &LongPagePaginationOptions,
    limits: &Limits,
    remaining: usize,
    pixels_left: &mut usize,
    protected: &[[f64; 2]],
) -> ResultOrOriginal<(usize, usize, f64, Vec<usize>)> {
    let [w, h] = page.size();
    if !w.is_finite()
        || !h.is_finite()
        || (w - source.width).abs() > 0.01
        || (h - source.height).abs() > 0.01
    {
        return Err(Skip("raster_geometry_mismatch"));
    }
    let objects = page.object_count();
    if objects == 0 {
        return Err(Skip("empty_long_page"));
    }
    if objects > limits.max_objects_per_page {
        return Err(limit("native_object_budget").into());
    }
    let mut scale = (options.dpi / 72.).min(MAX_WIDTH / w);
    if w * scale > MAX_WIDTH {
        scale = scale.next_down();
    }
    let width = (w * scale).ceil() as usize;
    let height = (h * scale).ceil() as usize;
    if width < 2 || height < 2 {
        return Err(Skip("raster_resolution_too_low"));
    }
    let pixels = width
        .checked_mul(height)
        .filter(|&pixels| pixels <= *pixels_left)
        .ok_or_else(|| limit("raster_pixel_budget"))?;
    *pixels_left -= pixels;
    let target = source.width * options.target_aspect_ratio * scale;
    if remaining < 2 || (height - 1) as f64 >= 1.5 * target * remaining as f64 {
        return Err(limit("output_page_budget").into());
    }
    let mut occupied = vec![false; height];
    visit_stripes(page, width, height, 0, height, |top, rows| {
        for (i, row) in rows.chunks_exact(width * 3).enumerate() {
            occupied[top + i] = row.iter().any(|&v| v < 246);
        }
        Ok(())
    })?;
    let points_per_pixel = 1. / scale;
    for [top, bottom] in links
        .iter()
        .map(|link| [link.rect[1], link.rect[3]])
        .chain(protected.iter().copied())
    {
        if bottom > 0. && top < source.height {
            let first = ((top / points_per_pixel).floor() as usize).min(height);
            let end = ((bottom / points_per_pixel).ceil() as usize).min(height);
            occupied[first..end].fill(true);
        }
    }
    Ok((
        width,
        height,
        scale,
        plan_cuts(&occupied, target, remaining)?,
    ))
}

fn visit_stripes(
    page: &RasterPage<'_>,
    width: usize,
    height: usize,
    start: usize,
    end: usize,
    mut visit: impl FnMut(usize, &[u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    for top in (start..end).step_by(STRIPE_ROWS) {
        let bottom = (top + STRIPE_ROWS).min(end);
        let guard_top = top.saturating_sub(GUARD_ROWS);
        let guard_bottom = (bottom + GUARD_ROWS).min(height);
        let rgb = page.render_rows(width, height, guard_top, guard_bottom)?;
        let stride = width * 3;
        visit(
            top,
            &rgb[(top - guard_top) * stride..(bottom - guard_top) * stride],
        )?;
    }
    Ok(())
}

fn plan_cuts(occupied: &[bool], target: f64, max_pages: usize) -> ResultOrOriginal<Vec<usize>> {
    let height = occupied.len() as f64;
    let mut cuts = vec![0];
    let mut start = 0.;
    while height - start > 1.5 * target {
        if cuts.len() >= max_pages {
            return Err(limit("output_page_budget").into());
        }
        let ideal = start + target;
        let lower = start + 0.65 * target;
        let upper = (start + 1.5 * target).min(height - 0.40 * target);
        // Include neighboring rows so a gap crossing the search window keeps
        // the same half-row padding as a full-page gap scan.
        let mut offset = (lower.floor() as usize).saturating_sub(2);
        let end = (upper.ceil() as usize + 2).min(occupied.len());
        let candidates = occupied[offset..end]
            .chunk_by(|a, b| a == b)
            .filter_map(|run| {
                let first = offset;
                offset += run.len();
                let low = lower.max(first as f64 + 0.5);
                let high = upper.min(offset as f64 - 0.5);
                if run[0] || run.len() < 2 {
                    return None;
                }
                (low <= high).then(|| ideal.clamp(low, high))
            });
        start = candidates
            .min_by(|a, b| (a - ideal).abs().total_cmp(&(b - ideal).abs()))
            .ok_or(Skip("no_safe_cut"))?;
        cuts.push(start.round_ties_even() as usize);
    }
    cuts.push(occupied.len());
    if cuts.len() < 3 || cuts.windows(2).any(|cut| cut[0] >= cut[1]) {
        return Err(Skip("no_safe_cut"));
    }
    Ok(cuts)
}

fn write_slice(
    doc: &mut Document,
    parent: ObjectId,
    width: f64,
    slice: Slice,
    links: &[Link],
) -> ObjectId {
    let [top, bottom] = slice.range;
    let height = bottom - top;
    let image = doc.add_object(Stream::new(dictionary! {
        "Type" => "XObject", "Subtype" => "Image", "Width" => slice.width as i64, "Height" => slice.rows as i64,
        "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "Filter" => "FlateDecode",
    }, slice.encoded));
    let commands = format!("q\n{width:.10} 0 0 {height:.10} 0 0 cm\n/image Do\nQ\n");
    let contents = doc.add_object(Stream::new(Dictionary::new(), commands.into_bytes()));
    let resources = dictionary! {"XObject" => dictionary! {"image" => image}};
    write_page(
        doc,
        parent,
        width,
        slice.range,
        contents,
        resources.into(),
        links,
    )
}

fn write_page(
    doc: &mut Document,
    parent: ObjectId,
    width: f64,
    range: [f64; 2],
    contents: ObjectId,
    resources: Object,
    links: &[Link],
) -> ObjectId {
    let [top, bottom] = range;
    let height = bottom - top;
    let bounds = Object::Array(vec![0.into(), 0.into(), width.into(), height.into()]);
    let id = doc.new_object_id();
    let mut page = dictionary! {
        "Type" => "Page", "Parent" => parent, "MediaBox" => bounds.clone(), "CropBox" => bounds,
        "Rotate" => 0, "Contents" => contents, "Resources" => resources,
    };
    let annotations: Vec<_> = links.iter().filter_map(|link| {
        let [left, start, right, end] = link.rect;
        let [left, start, right, end] = [left.max(0.), start.max(top), right.min(width), end.min(bottom)];
        (left < right && start < end).then(|| doc.add_object(dictionary! {
            "Type" => "Annot", "Subtype" => "Link", "P" => id,
            "Rect" => Object::Array([left, bottom - end, right, bottom - start].map(Object::from).into()),
            "Border" => Object::Array(vec![0.into(); 3]), "F" => link.flags,
            "A" => dictionary! { "S" => "URI", "URI" => link.uri.clone() },
        }).into())
    }).collect();
    if !annotations.is_empty() {
        page.set("Annots", Object::Array(annotations));
    }
    doc.set_object(id, page);
    id
}

fn mapping(
    output: usize,
    source: usize,
    range: [f64; 2],
    strategy: PaginationStrategy,
) -> PagePaginationMapping {
    PagePaginationMapping {
        output_page_index: output,
        source_page_index: source,
        source_y_range_pt: range,
        strategy,
    }
}

fn read_rect(obj: &Object) -> ResultOrOriginal<Rect> {
    let values = obj.as_array()?;
    let nums: Option<Vec<_>> = values.iter().map(number).collect();
    let coords: [f64; 4] = nums
        .and_then(|nums| nums.try_into().ok())
        .ok_or(Skip("page_geometry"))?;
    Rect::try_from(coords).map_err(|_| Skip("page_geometry"))
}

fn number(obj: &Object) -> Option<f64> {
    match obj {
        Object::Integer(value) => Some(*value as f64),
        Object::Real(value) => Some(*value),
        _ => None,
    }
}

fn has_any(dict: &Dictionary, keys: &[&[u8]]) -> bool {
    keys.iter().any(|key| dict.has(key))
}

fn limit(message: &str) -> Error {
    error(ErrorCode::ResourceLimit, message)
}

fn error(code: ErrorCode, message: &str) -> Error {
    Error {
        code,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn library() -> PathBuf {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.venv/Lib/site-packages/pypdfium2_raw/pdfium.dll");
        if workspace.is_file() {
            return workspace;
        }
        std::env::var_os("RAPIDDOC_PDFIUM_LIBRARY").map_or(workspace, PathBuf::from)
    }

    fn source(long_height: i64, content: &[u8]) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let root = doc.new_object_id();
        let normal_content =
            doc.add_object(Stream::new(dictionary! {}, b"5 10 15 20 re f".to_vec()));
        let normal = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => root, "Contents" => normal_content,
            "MediaBox" => vec![0.into(), 0.into(), 240.into(), 300.into()],
        });
        let contents = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        let annots: Vec<_> = ["https://example.org/section", "javascript:void(0)"]
            .map(|uri| {
                doc.add_object(dictionary! {
                    "Type" => "Annot", "Subtype" => "Link",
                    "Rect" => vec![20.into(), 795.into(), 130.into(), 818.into()],
                    "Border" => vec![0.into(); 3],
                    "A" => dictionary! { "S" => "URI", "URI" => Object::string_literal(uri) },
                })
                .into()
            })
            .into();
        let long = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => root, "Contents" => contents, "Annots" => annots,
        });
        doc.set_object(
            root,
            dictionary! {
                "Type" => "Pages", "Count" => 2, "Kids" => vec![normal.into(), long.into()],
                "MediaBox" => vec![0.into(), 0.into(), 240.into(), long_height.into()],
                "Resources" => dictionary! {},
            },
        );
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => root });
        doc.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn raster_slices_preserve_pixels_ranges_and_link_rectangles() {
        let library = library();
        let original = source(
            1200,
            b"1 0 0 rg 20 1115 100 70 re f 0 1 0 rg 20 775 110 35 re f 0 0 1 rg 20 471 100 33 re f",
        );
        let result = prepare_long_page_pdf(
            &library,
            &original,
            &RasterPaginationOptions::default(),
            &Limits::default(),
        )
        .unwrap();
        assert!(result.prepared(), "{:?}", result.reason);
        assert_eq!(result.omitted_links, 1);
        let (ordinary, parts) = result.page_mappings.split_first().unwrap();
        assert_eq!(ordinary.strategy, PaginationStrategy::Passthrough);
        assert_eq!(ordinary.source_y_range_pt, [0., 300.]);
        assert_eq!(parts[0].source_y_range_pt[0], 0.);
        assert_eq!(parts.last().unwrap().source_y_range_pt[1], 1200.);
        assert!(parts
            .iter()
            .all(|part| part.source_page_index == 1
                && part.strategy == PaginationStrategy::RenderPage));
        assert!(parts
            .windows(2)
            .all(|m| m[0].source_y_range_pt[1] == m[1].source_y_range_pt[0]));
        let output = Document::load_mem(&result.pdf_bytes).unwrap();
        let mut pixels = Vec::new();
        let mut link_count = 0;
        for (index, id) in output.page_iter().enumerate() {
            let page = output.get_dictionary(id).unwrap();
            if index == 0 {
                assert_eq!(output.get_page_content(id).unwrap(), b"5 10 15 20 re f\n");
                assert!(page.has(b"Resources"));
                continue;
            }
            let image = page
                .get(b"Resources")
                .unwrap()
                .as_dict()
                .unwrap()
                .get(b"XObject")
                .unwrap()
                .as_dict()
                .unwrap()
                .get_deref(b"image", &output)
                .unwrap()
                .as_stream()
                .unwrap();
            pixels.extend(image.decompressed_content().unwrap());
            for annotation in output.get_page_annotations(id).unwrap() {
                link_count += 1;
                let bottom = result.page_mappings[index].source_y_range_pt[1];
                let rect = read_rect(annotation.get(b"Rect").unwrap()).ok().unwrap();
                assert_eq!(
                    <[f64; 4]>::from(rect),
                    [20., bottom - 405., 130., bottom - 382.]
                );
                let action = annotation.get(b"A").unwrap().as_dict().unwrap();
                assert_eq!(
                    action.get(b"URI").unwrap().as_str().unwrap(),
                    b"https://example.org/section"
                );
            }
        }
        assert_eq!(link_count, 1);
        let expected = with_raster_document(&library, &original, |native| {
            native.with_page(1, |page| page.render_rows(480, 2400, 0, 2400))
        })
        .unwrap();
        assert_eq!(pixels, expected);
    }

    #[test]
    fn returns_original_when_whitespace_is_missing_or_pages_are_ordinary() {
        let options = RasterPaginationOptions::default();
        let limits = Limits::default();
        for (height, reason) in [(1200, "no_safe_cut"), (300, "not_long")] {
            let original = source(height, b"20 0 200 1200 re f");
            let result = prepare_long_page_pdf(&library(), &original, &options, &limits).unwrap();
            assert_eq!(result.reason, Some(reason));
            assert_eq!(result.pdf_bytes.as_ptr(), original.as_ptr());
            assert_eq!(result.page_mappings.len(), 2);
        }
    }

    fn marked_vector_source(first_tag: &str) -> Vec<u8> {
        let commands = format!(
            "{first_tag}\n/Artifact << /Type /Pagination /Subtype /Header >> BDC\nBT /F1 12 Tf 1 0 0 1 20 1155 Tm (Header) Tj ET EMC\nBT /F1 12 Tf 1 0 0 1 20 150 Tm /P BMC (Tail) Tj EMC ET EMC"
        );
        let mut document = Document::load_mem(&source(1200, commands.as_bytes())).unwrap();
        let id = document.page_iter().nth(1).unwrap();
        let page = document.get_object_mut(id).unwrap().as_dict_mut().unwrap();
        page.set("Resources", dictionary! {
            "Font" => dictionary! {
                "F1" => dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" }
            },
        });
        let mut bytes = Vec::new();
        document.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn vector_slices_keep_each_table_panel_and_all_rows() {
        let result = prepare_vector_long_page_pdf(
            &library(),
            include_bytes!("../../../tests/fixtures/long-table-panels.pdf"),
            &RasterPaginationOptions::default(),
            &Limits::default(),
        ).unwrap();
        assert!(result.prepared(), "{:?}", result.reason);
        let output = Document::load_mem(&result.pdf_bytes).unwrap();
        let mut rows = 0;
        for (i, id) in output.page_iter().enumerate() {
            let mapping = &result.page_mappings[i];
            assert_eq!(mapping.strategy, PaginationStrategy::VectorSplit);
            for y in mapping.source_y_range_pt {
                assert!((y % 240.).min(240. - y % 240.) < 18.);
            }
            let before = rows;
            for op in output.get_and_decode_page_content(id).unwrap().operations {
                if op.operator == "Tj" {
                    assert_eq!(op.operands[0].as_str().unwrap(), format!("Row {rows:02}").as_bytes());
                    rows += 1;
                }
            }
            assert!(rows > before && rows % 8 == 0);
        }
        assert_eq!(rows, 48);
    }

    #[test]
    fn vector_pagination_keeps_text_and_balances_nested_marks() {
        let original = marked_vector_source("/P << /MCID 7 /Lang (en-US) >> BDC");
        let result = prepare_vector_long_page_pdf(
            &library(),
            &original,
            &RasterPaginationOptions::default(),
            &Limits::default(),
        )
        .unwrap();
        assert!(result.prepared(), "{:?}", result.reason);
        assert_eq!(result.omitted_links, 1);
        let output = Document::load_mem(&result.pdf_bytes).unwrap();
        let mut shown = Vec::new();
        for (index, id) in output.page_iter().enumerate().skip(1) {
            let mapping = &result.page_mappings[index];
            assert_eq!(mapping.strategy, PaginationStrategy::VectorSplit);
            let operations = output.get_and_decode_page_content(id).unwrap().operations;
            let mut marks = 0;
            let mut words = Vec::new();
            for op in operations {
                match op.operator.as_str() {
                    "BMC" | "BDC" => marks += 1,
                    "EMC" => {
                        assert!(marks > 0);
                        marks -= 1;
                    }
                    "Tj" => {
                        assert_eq!(marks, 2);
                        words.push(op.operands[0].as_str().unwrap().to_vec());
                    }
                    _ => (),
                }
            }
            assert_eq!(marks, 0);
            shown.extend(words);
        }
        assert_eq!(shown, [b"Header".to_vec(), b"Tail".to_vec()]);
        let unsupported = marked_vector_source("/OC /Layer BDC");
        let result = prepare_vector_long_page_pdf(
            &library(),
            &unsupported,
            &RasterPaginationOptions::default(),
            &Limits::default(),
        )
        .unwrap();
        assert_eq!(result.reason, Some("unsupported_marked_content"));
        assert_eq!(result.pdf_bytes.as_ptr(), unsupported.as_ptr());
    }

    #[test]
    fn unified_strategy_prefers_vectors_and_matches_compatibility_wrappers() {
        let original = marked_vector_source("/P << /MCID 7 >> BDC");
        let library = library();
        let limits = Limits::default();
        let legacy = RasterPaginationOptions::default();
        let mut options = LongPagePaginationOptions::default();
        let vector = prepare_vector_long_page_pdf(&library, &original, &legacy, &limits).unwrap();
        let raster = prepare_long_page_pdf(&library, &original, &legacy, &limits).unwrap();
        assert!(vector.prepared() && raster.prepared());
        for (strategy, expected) in [
            (LongPageStrategy::Vector, &vector),
            (LongPageStrategy::Auto, &vector),
            (LongPageStrategy::Raster, &raster),
        ] {
            options.strategy = strategy;
            let actual = paginate_long_page_pdf(&library, &original, &options, &limits).unwrap();
            assert_eq!(actual.page_mappings, expected.page_mappings);
            assert_eq!(actual.pdf_bytes, expected.pdf_bytes);
            assert_eq!(actual.omitted_links, expected.omitted_links);
        }
    }

    #[test]
    fn auto_retries_unsupported_vector_content_but_preserves_resource_errors() {
        let original = marked_vector_source("/Span BMC");
        let library = library();
        let limits = Limits::default();
        let mut options = LongPagePaginationOptions::default();
        let strict = paginate_long_page_pdf(&library, &original, &options, &limits).unwrap();
        assert_eq!(strict.reason, Some("unsupported_marked_content"));
        assert_eq!(strict.pdf_bytes.as_ptr(), original.as_ptr());
        options.strategy = LongPageStrategy::Auto;
        let result = paginate_long_page_pdf(&library, &original, &options, &limits).unwrap();
        assert!(result.prepared());
        assert_eq!(
            result.page_mappings[0].strategy,
            PaginationStrategy::Passthrough
        );
        assert!(result.page_mappings[1..]
            .iter()
            .all(|page| page.strategy == PaginationStrategy::RenderPage));
        assert_eq!(result.omitted_links, 1);

        let original = marked_vector_source("/P BMC");
        let mut limits = limits;
        limits.max_chars_per_page = 1;
        let error = paginate_long_page_pdf(&library, &original, &options, &limits).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourceLimit);
        assert_eq!(error.message, "pagination_character_budget");
    }

    #[test]
    fn rotated_crop_keeps_top_down_mapping_and_links() {
        let original = source(
            1200,
            b"0 1 -1 0 1210 5 cm 20 1100 100 30 re f 20 600 100 30 re f",
        );
        let mut doc = Document::load_mem(&original).unwrap();
        let id = doc.page_iter().nth(1).unwrap();
        let page = doc.get_object_mut(id).unwrap().as_dict_mut().unwrap();
        page.set(
            "MediaBox",
            vec![0.into(), 0.into(), 1220.into(), 250.into()],
        );
        page.set(
            "CropBox",
            vec![10.into(), 5.into(), 1210.into(), 245.into()],
        );
        page.set("Rotate", 90);
        let annots = page.get(b"Annots").unwrap().as_array().unwrap().clone();
        for annot in annots {
            let dict = doc
                .get_object_mut(annot.as_reference().unwrap())
                .unwrap()
                .as_dict_mut()
                .unwrap();
            dict.set("Rect", vec![392.into(), 25.into(), 415.into(), 135.into()]);
        }
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let result = prepare_long_page_pdf(
            &library(),
            &bytes,
            &RasterPaginationOptions::default(),
            &Limits::default(),
        )
        .unwrap();
        assert!(result.prepared(), "{:?}", result.reason);
        assert_eq!(
            result.page_mappings.last().unwrap().source_y_range_pt[1],
            1200.
        );
        let output = Document::load_mem(&result.pdf_bytes).unwrap();
        let links: Vec<_> = output
            .page_iter()
            .enumerate()
            .flat_map(|(index, id)| {
                output
                    .get_page_annotations(id)
                    .unwrap()
                    .into_iter()
                    .map(move |annot| (index, annot))
            })
            .collect();
        let [(index, link)] = links.as_slice() else {
            panic!("expected one external link")
        };
        let bottom = result.page_mappings[*index].source_y_range_pt[1];
        let rect = read_rect(link.get(b"Rect").unwrap()).ok().unwrap();
        assert_eq!(
            <[f64; 4]>::from(rect),
            [20., bottom - 405., 130., bottom - 382.]
        );
    }

    #[test]
    fn rejects_over_budget_raster_before_allocating_stripes() {
        let original = source(220_000, b"20 0 200 1200 re f");
        let error = prepare_long_page_pdf(
            &library(),
            &original,
            &RasterPaginationOptions::default(),
            &Limits::default(),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourceLimit);
        assert_eq!(error.message, "raster_pixel_budget");
    }
}
