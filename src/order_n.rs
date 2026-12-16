//! The order-n algorithm (Frenkel and Smit, *Understanding Molecular
//! Simulation*, section 4.4.2; the multiple-window version of
//! Dubbeldam et al., Mol. Simul. 35, 1084 (2009), as in OCTP `fix
//! ordern`, Jamali et al., J. Chem. Inf. Model. 59, 1290 (2019)): the
//! correlations of a quantity over lags from one sample to
//! `B^N` samples, with `N` blocks of `B` elements each, at a memory cost
//! of `N B` stored values.
//!
//! Block `i` stores the quantity every `B^i` samples and keeps its last
//! `B` stores; each time block `i` stores, the new value is correlated
//! with every value the block holds, element `j` (counted back from the
//! newest) at the lag `j B^i` samples. A block starts once the run has
//! taken `B^i` samples. [`OrderN`] holds the stored values and the
//! number of correlations per lag; what a correlation adds up is the
//! caller's (`correlate` of [`OrderN::sample`]).

/// The stored values of the order-n algorithm: `blocks` blocks of
/// `elements` values of type `T`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OrderN<T> {
    elements: usize,
    /// The samples taken minus one (the first sample is the origin).
    count: usize,
    started: bool,
    /// Per block: one more than the values it stored (OCTP `nbe`).
    filled: Vec<usize>,
    /// Per block, oldest first: the stored values.
    stored: Vec<Vec<T>>,
    /// Per block and element: the correlations added up.
    correlations: Vec<Vec<f64>>,
}

impl<T: Clone> OrderN<T> {
    /// `blocks` blocks of `elements` values each.
    ///
    /// # Panics
    ///
    /// Without a block, or with fewer than two elements per block.
    pub fn new(blocks: usize, elements: usize) -> OrderN<T> {
        assert!(
            blocks >= 1 && elements >= 2,
            "order-n needs a block of at least two elements"
        );
        OrderN {
            elements,
            count: 0,
            started: false,
            filled: vec![1; blocks],
            stored: vec![Vec::new(); blocks],
            correlations: vec![vec![0.0; elements]; blocks],
        }
    }

    /// The number of blocks.
    pub fn blocks(&self) -> usize {
        self.stored.len()
    }

    /// Take the sample `current`: for every block due, `correlate(block,
    /// element, stored)` with each value the block holds (`element`
    /// indexes the block, the newest at `elements - 1`), then the block
    /// stores `current`. The first sample is the time origin: every
    /// block stores it, nothing correlates.
    pub fn sample(&mut self, current: &T, mut correlate: impl FnMut(usize, usize, &T)) {
        let elements = self.elements;
        if !self.started {
            self.started = true;
            for block in &mut self.stored {
                *block = vec![current.clone(); elements];
            }
            return;
        }
        self.count += 1;
        for i in 0..self.blocks() {
            // Block i starts after B^i samples and stores every B^i-th.
            let Some(stride) = elements.checked_pow(i as u32) else {
                break;
            };
            if stride > self.count {
                break;
            }
            if !self.count.is_multiple_of(stride) {
                continue;
            }
            let held = self.filled[i].min(elements);
            for j in (elements - held..elements).rev() {
                self.correlations[i][j] += 1.0;
                correlate(i, j, &self.stored[i][j]);
            }
            self.filled[i] += 1;
            self.stored[i].rotate_left(1);
            self.stored[i][elements - 1].clone_from(current);
        }
    }

    /// Every lag with at least one correlation, shortest first: `(block,
    /// element, lag in samples, correlations)`. A lag two blocks share
    /// (element `0` of block `i - 1` and the newest of block `i`) is
    /// given once, by the finer block, which correlated it more often.
    pub fn lags(&self) -> Vec<(usize, usize, usize, f64)> {
        let elements = self.elements;
        let mut lags = Vec::new();
        for (i, row) in self.correlations.iter().enumerate() {
            let Some(stride) = elements.checked_pow(i as u32) else {
                break;
            };
            for back in 1..=elements {
                if i > 0 && back == 1 {
                    continue;
                }
                let j = elements - back;
                if row[j] > 0.0 {
                    lags.push((i, j, back * stride, row[j]));
                }
            }
        }
        lags
    }
}

#[cfg(test)]
mod tests {
    use super::OrderN;

    #[test]
    fn every_lag_correlates_with_the_value_that_many_samples_back() {
        // The samples are the sample numbers: a correlation at lag L
        // sees `current - stored == L`.
        let mut order = OrderN::new(3, 4);
        let mut seen = Vec::new();
        for t in 0..200usize {
            let mut at = Vec::new();
            order.sample(&t, |i, j, stored| at.push((i, j, t - stored)));
            for (i, j, lag) in at {
                assert_eq!(lag, (4 - j) * 4usize.pow(i as u32), "block {i} element {j}");
                seen.push(lag);
            }
        }
        // Lags 1..4 (block 0), 8, 12, 16 (block 1), 32, 48, 64 (block 2).
        let lags: Vec<usize> = order.lags().iter().map(|l| l.2).collect();
        assert_eq!(lags, [1, 2, 3, 4, 8, 12, 16, 32, 48, 64]);
        // Block 0 correlates lag 1 at every sample after the first.
        assert!((order.lags()[0].3 - 199.0).abs() < 0.5);
        // Block 2 (stride 16) stored 12 times: the lags 32, 48 and 64
        // from its second, third and fourth store on.
        let block2: Vec<f64> = order
            .lags()
            .iter()
            .filter(|l| l.0 == 2)
            .map(|l| l.3)
            .collect();
        assert_eq!(block2, [11.0, 10.0, 9.0]);
        assert!(seen.contains(&64) && !seen.contains(&128));
    }

    #[test]
    fn a_short_run_only_gives_the_lags_it_reached() {
        let mut order = OrderN::new(10, 10);
        for t in 0..4usize {
            order.sample(&t, |_, _, _| {});
        }
        let lags: Vec<(usize, f64)> = order.lags().iter().map(|l| (l.2, l.3)).collect();
        assert_eq!(lags, [(1, 3.0), (2, 2.0), (3, 1.0)]);
    }
}
