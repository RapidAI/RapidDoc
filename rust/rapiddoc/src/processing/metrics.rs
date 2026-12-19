//! Shared arithmetic for the legacy processing kernels.
use crate::legacy_page::{invalid, limit};
use rapiddoc_core::Error;
use serde_json::Value;

pub(super) type Box4 = [f64; 4];
pub(super) fn number(v: &Value) -> Result<f64, Error> {
    let n = v.as_f64().filter(|n| n.is_finite()).ok_or_else(invalid)?;
    if n.abs() > 1e9 {
        return Err(limit());
    }
    Ok(n)
}
pub(super) fn rect(v: &Value) -> Result<Box4, Error> {
    let a = v.as_array().filter(|a| a.len() == 4).ok_or_else(invalid)?;
    Ok([
        number(&a[0])?,
        number(&a[1])?,
        number(&a[2])?,
        number(&a[3])?,
    ])
}

#[inline]
pub(super) fn rotate_box(b: Box4, p: [f64; 2], a: i64) -> Box4 {
    match a {
        90 => [b[1], p[0] - b[2], b[3], p[0] - b[0]],
        180 => [p[0] - b[2], p[1] - b[3], p[0] - b[0], p[1] - b[1]],
        270 => [p[1] - b[3], b[0], p[1] - b[1], b[2]],
        _ => b,
    }
}

#[inline]
pub(super) fn box_union(a: Box4, b: Box4) -> Box4 {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

#[inline]
pub(super) fn sort_work_factor(n: usize) -> usize {
    if n < 2 {
        1
    } else {
        usize::BITS as usize - (n - 1).leading_zeros() as usize + 1
    }
}

fn middle(values: &[f64]) -> f64 {
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.
    }
}

// Keep the original stable ordering for equal values, including signed zeros.
pub(super) fn finite_median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    middle(&values)
}

pub(crate) fn total_median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    middle(&values)
}

pub(super) fn median_or_one(values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 1.;
    }
    total_median(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_box_and_sort_operations() {
        let a = [1., 2., 4., 6.];
        assert_eq!(box_union(a, [0., 3., 5., 4.]), [0., 2., 5., 6.]);
        assert_eq!(rotate_box(a, [10., 20.], 90), [2., 6., 6., 9.]);
        assert_eq!([0, 1, 2, 3].map(sort_work_factor), [1, 1, 2, 3]);
    }

    use serde_json::json;

    #[test]
    fn preserves_ordering_and_midpoint() {
        assert_eq!(median_or_one(vec![]), 1.);
        assert_eq!(median_or_one(vec![0., 2., 5.]), 2.);
        for median in [finite_median, total_median] {
            assert_eq!(median(vec![5., 1., 3., 9.]), 4.);
            assert_eq!(median(vec![f64::MAX]), f64::MAX);
        }
        assert!(finite_median(vec![0., -0., 0.]).is_sign_negative());
        assert!(total_median(vec![0., -0., 0.]).is_sign_positive());
    }

    #[test]
    fn coordinates_keep_original_bounds_and_shape() {
        assert_eq!(
            rect(&json!([1e9, -1e9, 3, 4])).unwrap(),
            [1e9, -1e9, 3., 4.]
        );
        assert!(rect(&json!([1, 2, 3])).is_err());
        assert!(rect(&json!([1, 2, 3, 1e10])).is_err());
        assert!(rect(&json!([1, 2, 3, null])).is_err());
    }
}
