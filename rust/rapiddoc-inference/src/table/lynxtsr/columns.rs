use super::SIDE;

pub(super) fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
        .unwrap()
        .0
}

pub(super) fn runs(values: &[f32], start: usize, end: usize) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = start;
    while i < end {
        if values[i] <= 0. {
            i += 1;
            continue;
        }
        let begin = i;
        while i < end && values[i] > 0. {
            i += 1;
        }
        runs.push((begin, i, begin + argmax(&values[begin..i])));
    }
    runs
}

fn otsu(data: &[u8]) -> u8 {
    let mut histogram = [0usize; 256];
    for &v in data {
        histogram[v as usize] += 1;
    }
    let total: usize = histogram.iter().enumerate().map(|(i, n)| i * n).sum();
    let mut count = 0;
    let mut sum = 0;
    let mut best = 0.;
    let mut result = 0;
    for (i, n) in histogram.into_iter().enumerate() {
        count += n;
        sum += i * n;
        if count == 0 || count == data.len() {
            continue;
        }
        let other = data.len() - count;
        let diff = sum as f64 / count as f64 - (total - sum) as f64 / other as f64;
        let variance = count as f64 * other as f64 * diff * diff;
        if variance > best {
            best = variance;
            result = i as u8;
        }
    }
    result
}

fn intervals(values: impl IntoIterator<Item = bool>) -> Vec<(usize, usize)> {
    let mut start = None;
    let mut out = Vec::new();
    for (i, value) in values.into_iter().chain([false]).enumerate() {
        match (value, start) {
            (true, None) => start = Some(i),
            (false, Some(a)) => {
                out.push((a, i));
                start = None;
            }
            _ => (),
        }
    }
    out
}

fn median(mut values: Vec<usize>) -> f64 {
    values.sort_unstable();
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) as f64 / 2.
}

pub(super) struct Text<'a> {
    canvas: &'a [u8],
    w: usize,
    h: usize,
    occupied: Vec<usize>,
    lines: Vec<Vec<bool>>,
    height: f64,
}

impl<'a> Text<'a> {
    pub(super) fn new(canvas: &'a [u8], w: usize, h: usize) -> Self {
        let grey: Vec<_> = canvas
            .chunks_exact(SIDE * 3)
            .take(h)
            .flat_map(|r| {
                r[..w * 3].chunks_exact(3).map(|p| {
                    ((3735 * u32::from(p[0])
                        + 19235 * u32::from(p[1])
                        + 9798 * u32::from(p[2])
                        + 16384)
                        >> 15) as u8
                })
            })
            .collect();
        let threshold = otsu(&grey);
        let inverse = grey.iter().filter(|&&x| x <= threshold).count() * 2 > grey.len();
        let mut columns = vec![false; w];
        let mut line_ink = Vec::with_capacity(grey.len());
        for row in grey.chunks_exact(w) {
            let is_ink = |x: u8| (x <= threshold) != inverse;
            if row.iter().filter(|&&x| is_ink(x)).count() * 2 < w {
                for (has, &v) in columns.iter_mut().zip(row) {
                    *has |= is_ink(v);
                }
            }
            let mut samples: Vec<_> = row.iter().step_by(3).copied().collect();
            let middle = samples.len() / 2;
            let (_, background, _) = samples.select_nth_unstable(middle);
            line_ink.extend(row.iter().map(|v| v.abs_diff(*background)));
        }
        let mut occupied = vec![0; w + 1];
        for (i, value) in columns.into_iter().enumerate() {
            occupied[i + 1] = occupied[i] + usize::from(value);
        }
        let threshold = otsu(&line_ink).max(24);
        let mut ink: Vec<_> = line_ink.into_iter().map(|v| v > threshold).collect();
        if h >= 24 {
            for x in 0..w {
                if (0..h).filter(|&y| ink[y * w + x]).count() * 10 >= 7 * h {
                    for y in 0..h {
                        ink[y * w + x] = false;
                    }
                }
            }
        }
        let mut bands = intervals(ink.chunks_exact(w).map(|r| r.iter().any(|v| *v)));
        bands.retain(|(a, b)| b - a >= 2);
        let mut height = if bands.is_empty() {
            8.
        } else {
            median(bands.iter().map(|(a, b)| b - a).collect())
        };
        if bands.len() == 1 && height > 24. {
            height = 8.;
        }
        let bands: Vec<_> = bands
            .into_iter()
            .flat_map(|(a, b)| {
                let len = b - a;
                let n = if len as f64 > 1.8 * height {
                    ((len as f64 / height.max(4.)).round_ties_even() as usize).max(1)
                } else {
                    1
                };
                (0..n).map(move |i| (a + len * i / n, a + len * (i + 1) / n))
            })
            .collect();
        let height = if bands.is_empty() {
            8.
        } else {
            median(bands.iter().map(|(a, b)| b - a).collect())
        };
        let kernel = ((height * 0.8).round_ties_even() as usize | 1).max(3);
        let lines = bands
            .into_iter()
            .map(|(a, b)| {
                let mut line: Vec<_> = (0..w).map(|x| (a..b).any(|y| ink[y * w + x])).collect();
                let words = intervals(line.iter().copied());
                for pair in words.windows(2) {
                    let (lo, hi) = (pair[0].1, pair[1].0);
                    if hi - lo < kernel {
                        line[lo..hi].fill(true);
                    }
                }
                line
            })
            .collect();
        Self {
            canvas,
            w,
            h,
            occupied,
            lines,
            height,
        }
    }

    pub(super) fn cuts(&self, scores: &[f32], count: usize) -> Vec<usize> {
        let n = scores.len();
        if n < 3 {
            return Vec::new();
        }
        let mut peaks: Vec<_> = (1..n - 1)
            .filter(|&i| scores[i] >= scores[i - 1] && scores[i] > scores[i + 1])
            .collect();
        let need = count.max(1).min(peaks.len() + 1) - 1;
        if need == 0 {
            return Vec::new();
        }
        let mut runs = runs(scores, 1, n - 1);
        runs.sort_by(|a, b| scores[b.2].total_cmp(&scores[a.2]));
        peaks.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let used = &runs[..runs.len().min(need)];
        let mut base: Vec<_> = used.iter().map(|r| r.2).collect();
        for &q in &peaks {
            if base.len() == need {
                break;
            }
            if !base.contains(&q) && !used.iter().any(|&(a, b, _)| (a..b).contains(&q)) {
                base.push(q);
            }
        }
        base.sort_unstable();
        let cuts = if need > 1 && self.occupied[self.w] > 0 {
            self.one_per_gap(n, need, &base, &runs, &peaks)
        } else {
            base
        };
        self.move_cuts(scores, cuts)
    }

    fn one_per_gap(
        &self,
        n: usize,
        need: usize,
        base: &[usize],
        runs: &[(usize, usize, usize)],
        peaks: &[usize],
    ) -> Vec<usize> {
        let edges: Vec<_> = [0]
            .into_iter()
            .chain(base.iter().copied())
            .chain([n])
            .collect();
        let wide = 0.75 * median(edges.windows(2).map(|p| p[1] - p[0]).collect());
        let same = |a: usize, b: usize| {
            let (a, b) = (a.min(b), a.max(b));
            let (lo, hi) = ((a + 1) * 2, (b * 2).min(self.w));
            ((b - a) as f64) < wide && (hi <= lo || self.occupied[hi] - self.occupied[lo] < 2)
        };
        let mut cuts = Vec::new();
        let mut taken = Vec::new();
        for (q, range) in runs
            .iter()
            .map(|&(a, b, q)| (q, Some(a..b)))
            .chain(peaks.iter().map(|&q| (q, None)))
        {
            if cuts.len() == need {
                break;
            }
            if cuts.contains(&q)
                || (range.is_none()
                    && taken
                        .iter()
                        .any(|r: &std::ops::Range<usize>| r.contains(&q)))
            {
                continue;
            }
            if cuts
                .iter()
                .copied()
                .filter(|&p| p < q)
                .max()
                .is_some_and(|p| same(p, q))
                || cuts
                    .iter()
                    .copied()
                    .filter(|&p| p > q)
                    .min()
                    .is_some_and(|p| same(q, p))
            {
                continue;
            }
            cuts.push(q);
            if let Some(range) = range {
                taken.push(range);
            }
        }
        cuts.sort_unstable();
        cuts
    }

    fn support(&self, a: usize, b: usize) -> f64 {
        if b.saturating_sub(a) < 2 {
            return 0.;
        }
        self.lines
            .iter()
            .map(|line| {
                let mut n = line[a..b].iter().filter(|x| **x).count() as isize;
                if a > 0 && line[a - 1] && line[a] {
                    n -= line[a..b].iter().take_while(|v| **v).count() as isize;
                }
                if b < self.w && line[b - 1] && line[b] {
                    n -= line[a..b].iter().rev().take_while(|v| **v).count() as isize;
                }
                (n as f64 / (1.5 * self.height)).clamp(0., 1.)
            })
            .sum()
    }

    fn move_cuts(&self, scores: &[f32], mut cuts: Vec<usize>) -> Vec<usize> {
        if cuts.is_empty() || self.lines.len() < 2 {
            return cuts;
        }
        let gaps: Vec<_> =
            intervals((0..self.w).map(|x| self.lines.iter().filter(|r| r[x]).take(2).count() <= 1))
                .into_iter()
                .filter(|&(a, b)| a > 0 && b < self.w && ((b - a) as f64) >= 0.6 * self.height)
                .collect();
        for _ in 0..3 {
            let edges: Vec<_> = [0]
                .into_iter()
                .chain(cuts.iter().map(|x| (2 * x + 2).min(self.w)))
                .chain([self.w])
                .collect();
            let mut best: Option<(f64, usize, usize, usize)> = None;
            for &(a, b) in &gaps {
                if edges[1..edges.len() - 1]
                    .iter()
                    .any(|&x| x >= a - 1 && x <= b + 1)
                {
                    continue;
                }
                let k = edges.partition_point(|&x| x <= a) - 1;
                let v = self.support(edges[k], a).min(self.support(b, edges[k + 1]));
                if best.is_none_or(|(best, l, r, _)| v > best || (v == best && b - a > r - l)) {
                    best = Some((v, a, b, k));
                }
            }
            let Some((score, a, b, k)) = best else {
                break;
            };
            let mut donors: Vec<_> = edges
                .windows(2)
                .enumerate()
                .map(|(i, e)| (self.support(e[0], e[1]), i))
                .filter(|(v, i)| {
                    *v <= (0.5 * self.lines.len() as f64).max(1.) && *i != k && score >= *v + 0.5
                })
                .collect();
            donors.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let donor = donors.into_iter().find_map(|(_, i)| {
                i.checked_sub(1)
                    .into_iter()
                    .chain([i])
                    .filter(|&q| q < cuts.len() && !self.drawn_at(2 * cuts[q] + 1))
                    .min_by(|&q, &p| scores[cuts[q]].total_cmp(&scores[cuts[p]]).then(q.cmp(&p)))
            });
            let pick = (a.div_ceil(2).max(1)..(b / 2).min(scores.len() - 1))
                .filter(|q| !cuts.contains(q))
                .max_by(|&q, &p| scores[q].total_cmp(&scores[p]).then(p.cmp(&q)));
            if let (Some(i), Some(q)) = (donor, pick) {
                cuts[i] = q;
                cuts.sort_unstable();
            } else {
                break;
            }
        }
        cuts
    }

    fn drawn_at(&self, x: usize) -> bool {
        let a = 6.max(x.saturating_sub(3));
        let b = self.w.saturating_sub(7).min(x + 3);
        if b < a {
            return false;
        }
        let rgb = |y: usize, x: usize| &self.canvas[(y * SIDE + x) * 3..][..3];
        let grey = |y, x| rgb(y, x).iter().map(|&v| f64::from(v)).sum::<f64>() / 3.;
        for x in a..=b {
            let hits = (0..self.h)
                .filter(|&y| {
                    (x - 1..=x + 1).any(|u| {
                        [2, 4].into_iter().any(|s| {
                            let (l, c, r) = (grey(y, u - s), grey(y, u), grey(y, u + s));
                            l.min(r) - c > 16. || c - l.max(r) > 16.
                        })
                    })
                })
                .count();
            if hits * 2 >= self.h {
                return true;
            }
            let steps = (0..self.h)
                .filter(|&y| {
                    (0..3).any(|c| {
                        let l = (x - 5..x - 1).map(|u| i32::from(rgb(y, u)[c])).sum::<i32>();
                        let r = (x + 2..x + 6).map(|u| i32::from(rgb(y, u)[c])).sum::<i32>();
                        (l - r).abs() > 64
                    })
                })
                .count();
            if steps * 2 >= self.h {
                return true;
            }
        }
        false
    }
}
