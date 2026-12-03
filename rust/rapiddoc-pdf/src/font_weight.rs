//! Recover out-of-range PDFium estimates from the embedded OpenType font.
//! SFNT fallback based on DocVortex v0.7.2 (MIT).

use pdfium_render::prelude::*;
use std::collections::HashMap;

const MAX_FONT_BYTES: usize = 64 * 1024 * 1024;

/// A page-local cache keyed by handles because distinct embedded fonts can share a name.
#[derive(Default)]
pub(crate) struct FontWeights {
    objects: HashMap<usize, i32>,
    fonts: HashMap<usize, i32>,
}

impl FontWeights {
    /// Call under the PDFium lock. The object and font handles must belong to this page.
    pub(crate) unsafe fn resolve(
        &mut self,
        api: &dyn PdfiumLibraryBindings,
        weight: i32,
        text_object: impl FnOnce() -> FPDF_PAGEOBJECT,
    ) -> i32 {
        if weight <= 1000 {
            return if weight > 0 { weight } else { -1 };
        }
        let object = text_object();
        if object.is_null() {
            return -1;
        }
        *self.objects.entry(object as usize).or_insert_with(|| {
            let font = api.FPDFTextObj_GetFont(object);
            if font.is_null() {
                return -1;
            }
            *self
                .fonts
                .entry(font as usize)
                .or_insert_with(|| embedded_weight(api, font).unwrap_or(-1))
        })
    }
}

unsafe fn embedded_weight(api: &dyn PdfiumLibraryBindings, font: FPDF_FONT) -> Option<i32> {
    if api.FPDFFont_GetIsEmbedded(font) != 1 {
        return None;
    }
    let mut size = 0;
    if api.FPDFFont_GetFontData(font, std::ptr::null_mut(), 0, &mut size) == 0
        || !(12..=MAX_FONT_BYTES).contains(&size)
    {
        return None;
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).ok()?;
    bytes.resize(size, 0);
    let mut written = 0;
    if api.FPDFFont_GetFontData(font, bytes.as_mut_ptr(), size, &mut written) == 0 {
        return None;
    }
    sfnt_weight(bytes.get(..written)?)
}

fn sfnt_weight(bytes: &[u8]) -> Option<i32> {
    if !matches!(bytes.get(..4)?, b"\0\x01\0\0" | b"OTTO" | b"true") {
        return None;
    }
    let count = usize::from(u16::from_be_bytes(bytes.get(4..6)?.try_into().ok()?));
    let directory = bytes.get(12..12 + count * 16)?;
    for entry in directory.chunks_exact(16) {
        if &entry[..4] == b"OS/2" {
            let offset = u32::from_be_bytes(entry[8..12].try_into().ok()?) as usize;
            let length = u32::from_be_bytes(entry[12..16].try_into().ok()?) as usize;
            let table = bytes.get(offset..offset.checked_add(length)?)?;
            let weight = i32::from(u16::from_be_bytes(table.get(4..6)?.try_into().ok()?));
            return (1..=1000).contains(&weight).then_some(weight);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::sfnt_weight;

    #[test]
    fn reads_only_valid_weights_from_a_complete_os2_table() {
        let mut bytes = [0u8; 34];
        bytes[..6].copy_from_slice(&[0, 1, 0, 0, 0, 1]);
        bytes[12..16].copy_from_slice(b"OS/2");
        bytes[20..24].copy_from_slice(&28u32.to_be_bytes());
        bytes[24..28].copy_from_slice(&6u32.to_be_bytes());
        for weight in [1u16, 400, 700, 1000] {
            bytes[32..34].copy_from_slice(&weight.to_be_bytes());
            assert_eq!(sfnt_weight(&bytes), Some(i32::from(weight)));
        }
        for end in 0..bytes.len() {
            assert_eq!(sfnt_weight(&bytes[..end]), None);
        }
        bytes[32..34].copy_from_slice(&1001u16.to_be_bytes());
        assert_eq!(sfnt_weight(&bytes), None);
    }
}
