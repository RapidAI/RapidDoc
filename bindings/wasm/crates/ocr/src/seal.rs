// C ABI adapter for the same Clipper implementation used by seal::offset_polygon.
// The OCR call site accepts only four corners. No GEOS loader or seal model here.
use rapiddoc_core::{Error, ErrorCode};
unsafe extern "C" {
    fn rd_seal_offset(
        xy: *const i64,
        n: usize,
        delta: f64,
        result: *mut i64,
        capacity: usize,
    ) -> isize;
}
pub(crate) fn offset_polygon(
    rect: &[[f64; 2]; 4],
    delta: f64,
) -> Result<Option<Vec<[f64; 2]>>, Error> {
    let input = rect.map(|p| p.map(|v| v as i64));
    let mut output = vec![[0i64; 2]; rect.len() * 64 + 4096];
    // Both buffers contain the requested number of contiguous XY pairs.
    let n = unsafe {
        rd_seal_offset(
            input.as_ptr().cast(),
            input.len(),
            delta,
            output.as_mut_ptr().cast(),
            output.len(),
        )
    };
    match n {
        -1 | 0 => Ok(None),
        n if n > 0 && (n as usize) <= output.len() => Ok(Some(
            output[..n as usize]
                .iter()
                .map(|p| p.map(|v| v as f64))
                .collect(),
        )),
        _ => Err(Error {
            code: if n == -2 {
                ErrorCode::ResourceLimit
            } else {
                ErrorCode::InvalidInput
            },
            message: "Clipper offset failed".into(),
        }),
    }
}
