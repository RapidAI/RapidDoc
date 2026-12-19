//! OCR-only XYCut++. Scan occupied intervals instead of allocating a pixel histogram.
fn groups(ids: &mut [usize], boxes: &[[i64; 4]], axis: usize) -> Vec<std::ops::Range<usize>> {
    ids.sort_by_key(|&i| boxes[i][axis]);
    let mut ranges = vec![];
    let mut start = 0;
    let mut end = i64::MIN;
    for (n, &i) in ids.iter().enumerate() {
        let b = boxes[i];
        if n > 0 && b[axis] > end {
            ranges.push(start..n);
            start = n;
        }
        end = end.max(b[axis + 2]);
    }
    ranges.push(start..ids.len());
    ranges
}

pub(super) fn order(bounds: &[[f64; 4]]) -> Vec<usize> {
    let original = || (0..bounds.len()).collect::<Vec<_>>();
    if bounds.len() < 2 {
        return original();
    }
    let horizontal = bounds
        .iter()
        .filter(|b| (b[2] - b[0]) * 1.5 >= b[3] - b[1])
        .count();
    let axis = usize::from(horizontal * 2 < bounds.len());
    let boxes = bounds
        .iter()
        .map(|b| b.map(|x| x as i64))
        .collect::<Vec<_>>();
    if boxes.iter().any(|b| b[0] >= b[2] || b[1] >= b[3]) {
        return original();
    }
    let mut ids = original();
    let mut pending = vec![(0..ids.len(), 0)];
    while let Some((range, depth)) = pending.pop() {
        if depth > 128 {
            return original();
        }
        let slice = &mut ids[range.clone()];
        for first in groups(slice, &boxes, axis) {
            let start = range.start + first.start;
            let second = groups(&mut slice[first], &boxes, 1 - axis);
            if second.len() > 1 {
                for part in second {
                    if part.len() > 1 {
                        pending.push((start + part.start..start + part.end, depth + 1));
                    }
                }
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn columns_and_vertical_text() {
        assert_eq!(
            order(&[
                [150., 0., 210., 15.],
                [0., 0., 60., 15.],
                [150., 20., 210., 35.],
                [0., 20., 60., 35.]
            ]),
            [1, 3, 0, 2]
        );
        assert_eq!(
            order(&[[15., 0., 20., 50.], [0., 60., 5., 110.], [0., 0., 5., 50.]]),
            [2, 0, 1]
        );
        assert_eq!(
            order(&[
                [0., 0., 100., 10.],
                [55., 20., 90., 30.],
                [0., 20., 40., 30.]
            ]),
            [0, 2, 1]
        );
        assert_eq!(order(&[[2., 2., 2., 2.], [0., 0., 2., 2.]]), [0, 1]);
    }
}
