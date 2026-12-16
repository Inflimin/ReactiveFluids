//! Multi-tau correlator (Ramírez, Sukumaran, Vorselaars and Likhtman,
//! J. Chem. Phys. 133, 154103 (2010)), many channels at once.
//!
//! Level 0 holds the last `p` samples and correlates lags `0..p-1`
//! exactly. Every `m` samples of level `l` are averaged into one sample of
//! level `l + 1`, which correlates lags `p/m .. p-1` in units of `m^(l+1)`
//! samples. Memory and cost per sample are `O(p levels)` per channel; the
//! long lags are correlations of block averages (a known, small smoothing
//! of fast-decaying parts at long lag; `tests` compare with a direct
//! correlation). Channel `c` correlates with itself; the caller adds
//! channels up (e.g. `J_x, J_y, J_z`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiTau {
    pub channels: usize,
    pub p: usize,
    pub m: usize,
    pub levels: usize,
    /// `shift[l][k * channels + c]`, ring buffer of the last `p` samples.
    shift: Vec<Vec<f64>>,
    head: Vec<usize>,
    filled: Vec<usize>,
    /// `corr[l][k * channels + c]` sums, `count[l][k]` numbers.
    corr: Vec<Vec<f64>>,
    count: Vec<Vec<f64>>,
    acc: Vec<Vec<f64>>,
    nacc: Vec<usize>,
    /// Channel sums (the means).
    pub sum: Vec<f64>,
    pub samples: u64,
}

impl MultiTau {
    /// # Panics
    /// If `p` is not a multiple of `m` or `m < 2`.
    pub fn new(channels: usize, p: usize, m: usize, levels: usize) -> MultiTau {
        assert!(
            m >= 2 && p.is_multiple_of(m) && p >= 2 * m,
            "multi-tau needs m >= 2 dividing p >= 2m"
        );
        MultiTau {
            channels,
            p,
            m,
            levels,
            shift: vec![vec![0.0; p * channels]; levels],
            head: vec![0; levels],
            filled: vec![0; levels],
            corr: vec![vec![0.0; p * channels]; levels],
            count: vec![vec![0.0; p]; levels],
            acc: vec![vec![0.0; channels]; levels],
            nacc: vec![0; levels],
            sum: vec![0.0; channels],
            samples: 0,
        }
    }

    pub fn add(&mut self, x: &[f64]) {
        assert_eq!(x.len(), self.channels);
        for (s, v) in self.sum.iter_mut().zip(x) {
            *s += v;
        }
        self.samples += 1;
        self.push(0, x);
    }

    fn push(&mut self, l: usize, x: &[f64]) {
        if l >= self.levels {
            return;
        }
        let (p, c) = (self.p, self.channels);
        let h = (self.head[l] + p - 1) % p;
        self.head[l] = h;
        self.shift[l][h * c..(h + 1) * c].copy_from_slice(x);
        self.filled[l] = (self.filled[l] + 1).min(p);
        let kmin = if l == 0 { 0 } else { p / self.m };
        // corr[k] += x(now) * x(now - k) for the filled lags, each channel
        // as one product added to one sum: the same arithmetic as a loop
        // over k with `(h + k) % p`, without the division and the bounds
        // checks (the slices let the channel loop vectorise).
        let (shift, corr) = (&self.shift[l], &mut self.corr[l]);
        let now = &shift[h * c..(h + 1) * c];
        for k in kmin..self.filled[l] {
            let slot = if h + k < p { h + k } else { h + k - p };
            let past = &shift[slot * c..(slot + 1) * c];
            let sums = &mut corr[k * c..(k + 1) * c];
            for ((s, a), b) in sums.iter_mut().zip(now).zip(past) {
                *s += a * b;
            }
            self.count[l][k] += 1.0;
        }
        for ch in 0..c {
            self.acc[l][ch] += x[ch];
        }
        self.nacc[l] += 1;
        if self.nacc[l] == self.m {
            let avg: Vec<f64> = self.acc[l].iter().map(|v| v / self.m as f64).collect();
            self.acc[l].iter_mut().for_each(|v| *v = 0.0);
            self.nacc[l] = 0;
            self.push(l + 1, &avg);
        }
    }

    /// `(lag in samples, <x_c(0) x_c(lag)> per channel)`, shortest first.
    pub fn result(&self) -> Vec<(usize, Vec<f64>)> {
        let c = self.channels;
        let mut out = Vec::new();
        for l in 0..self.levels {
            let unit = self.m.pow(l as u32);
            let kmin = if l == 0 { 0 } else { self.p / self.m };
            for k in kmin..self.p {
                let n = self.count[l][k];
                if n > 0.0 {
                    out.push((
                        k * unit,
                        (0..c).map(|ch| self.corr[l][k * c + ch] / n).collect(),
                    ));
                }
            }
        }
        out
    }

    pub fn mean(&self) -> Vec<f64> {
        self.sum
            .iter()
            .map(|s| s / (self.samples.max(1)) as f64)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_lags_are_exact_and_long_lags_close_for_a_smooth_signal() {
        // Slow compared with the averaging blocks of the lags tested (the
        // block averages smooth components of period ~ block size: a
        // property of the method, documented above).
        let n = 200_000;
        let x: Vec<f64> = (0..n)
            .map(|t| (t as f64 * 3e-4).sin() + 0.3 * (t as f64 * 1.1e-4).cos())
            .collect();
        let mut mt = MultiTau::new(1, 16, 2, 12);
        for v in &x {
            mt.add(&[*v]);
        }
        for (lag, c) in mt.result().into_iter().filter(|r| r.0 <= n / 16) {
            let direct: f64 =
                (0..n - lag).map(|t| x[t] * x[t + lag]).sum::<f64>() / (n - lag) as f64;
            let tol = if lag < 16 { 1e-12 } else { 6e-3 }; // 1% of the variance
            assert!(
                (c[0] - direct).abs() < tol,
                "lag {lag}: {} vs {direct}",
                c[0]
            );
        }
    }
}
