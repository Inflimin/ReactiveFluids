//! The periodic orthorhombic box.

use crate::vec3::V3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Space {
    pub l: V3,
    inv: V3,
}

impl Space {
    pub fn new(l: V3) -> Space {
        assert!(l.iter().all(|&x| x > 0.0), "box edges must be positive");
        Space { l, inv: [1.0 / l[0], 1.0 / l[1], 1.0 / l[2]] }
    }

    pub fn cube(edge: f64) -> Space {
        Space::new([edge; 3])
    }

    pub fn volume(&self) -> f64 {
        self.l[0] * self.l[1] * self.l[2]
    }

    pub fn min_edge(&self) -> f64 {
        self.l[0].min(self.l[1]).min(self.l[2])
    }

    /// The minimum image of a displacement (any input magnitude).
    #[inline(always)]
    pub fn image(&self, d: V3) -> V3 {
        [
            d[0] - self.l[0] * (d[0] * self.inv[0]).round(),
            d[1] - self.l[1] * (d[1] * self.inv[1]).round(),
            d[2] - self.l[2] * (d[2] * self.inv[2]).round(),
        ]
    }

    /// Wrap a position into `[0, L)`; returns the image shift added.
    #[inline(always)]
    pub fn wrap(&self, x: &mut V3) -> [i64; 3] {
        let mut shift = [0; 3];
        for k in 0..3 {
            let n = (x[k] * self.inv[k]).floor();
            if n != 0.0 {
                x[k] -= n * self.l[k];
                shift[k] = n as i64;
                // Guard the rounding edge x = L exactly.
                if x[k] >= self.l[k] {
                    x[k] -= self.l[k];
                    shift[k] += 1;
                }
            }
        }
        shift
    }

    /// Fractional cell index along axis `k` for `nc` cells.
    #[inline(always)]
    pub fn cell(&self, x: f64, k: usize, nc: usize) -> usize {
        let f = (x * self.inv[k]).rem_euclid(1.0);
        ((f * nc as f64) as usize).min(nc - 1)
    }
}
