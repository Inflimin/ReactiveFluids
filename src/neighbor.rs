//! Verlet neighbour list of the interaction sites, built from a cell list.
//!
//! The list holds every pair `i < j` closer than `radius = r_cut + skin`
//! when it was built, in compressed rows (`start[i]..start[i+1]` index
//! `partners`). It stays complete while no site has moved more than
//! `skin / 2` from its position at the build: two sites then approach by
//! less than `skin`, so no pair inside `r_cut` can be missing.

use crate::space::Space;
use crate::vec3::{V3, norm2, sub};

#[derive(Debug, Clone, Default)]
pub struct VerletList {
    pub skin: f64,
    pub radius: f64,
    pub start: Vec<u32>,
    pub partners: Vec<u32>,
    /// Site positions at the build.
    reference: Vec<V3>,
    pub builds: u64,
    // Cell-list scratch, kept between builds (no allocation per build).
    head: Vec<u32>,
    next: Vec<u32>,
    cell: Vec<u32>,
    row: Vec<u32>,
}

const EMPTY: u32 = u32::MAX;

impl VerletList {
    pub fn new(skin: f64) -> VerletList {
        assert!(skin > 0.0, "the skin must be positive");
        VerletList { skin, ..VerletList::default() }
    }

    /// Rebuild for sites `s` (any periodic image) and cut-off `r_cut`.
    ///
    /// # Panics
    /// If the box is too small for a unique minimum image (`L/2 <= radius`).
    pub fn build(&mut self, space: &Space, s: &[V3], r_cut: f64) {
        self.radius = r_cut + self.skin;
        assert!(
            0.5 * space.min_edge() > self.radius,
            "box edge {} too small for r_cut + skin = {} (need L > 2 (r_cut + skin))",
            space.min_edge(),
            self.radius
        );
        let n = s.len();
        let r2max = self.radius * self.radius;
        let nc: [usize; 3] = std::array::from_fn(|k| (space.l[k] / self.radius).floor() as usize);
        self.start.clear();
        self.partners.clear();
        self.start.push(0);
        if nc.iter().any(|&c| c < 3) {
            // Small box: all pairs (each pair once, minimum image).
            for i in 0..n {
                for j in i + 1..n {
                    if norm2(space.image(sub(s[j], s[i]))) < r2max {
                        self.partners.push(j as u32);
                    }
                }
                self.start.push(self.partners.len() as u32);
            }
        } else {
            let ncell = nc[0] * nc[1] * nc[2];
            self.head.clear();
            self.head.resize(ncell, EMPTY);
            self.next.resize(n, EMPTY);
            self.cell.resize(n, 0);
            for (i, si) in s.iter().enumerate() {
                let c: [usize; 3] = std::array::from_fn(|k| space.cell(si[k], k, nc[k]));
                let id = (c[0] * nc[1] + c[1]) * nc[2] + c[2];
                self.cell[i] = id as u32;
                self.next[i] = self.head[id];
                self.head[id] = i as u32;
            }
            for i in 0..n {
                let id = self.cell[i] as usize;
                let c = [id / (nc[1] * nc[2]), (id / nc[2]) % nc[1], id % nc[2]];
                self.row.clear();
                for dx in [nc[0] - 1, 0, 1] {
                    for dy in [nc[1] - 1, 0, 1] {
                        for dz in [nc[2] - 1, 0, 1] {
                            let nb = (((c[0] + dx) % nc[0]) * nc[1] + (c[1] + dy) % nc[1]) * nc[2]
                                + (c[2] + dz) % nc[2];
                            let mut j = self.head[nb];
                            while j != EMPTY {
                                if j as usize > i
                                    && norm2(space.image(sub(s[j as usize], s[i]))) < r2max
                                {
                                    self.row.push(j);
                                }
                                j = self.next[j as usize];
                            }
                        }
                    }
                }
                // Ascending partners: the list (and so the summation order
                // of the forces) depends only on the positions.
                self.row.sort_unstable();
                self.partners.extend_from_slice(&self.row);
                self.start.push(self.partners.len() as u32);
            }
        }
        self.reference.clear();
        self.reference.extend_from_slice(s);
        self.builds += 1;
    }

    /// `true` once some site has moved more than `skin / 2` since the build.
    pub fn stale(&self, space: &Space, s: &[V3]) -> bool {
        if self.reference.len() != s.len() {
            return true;
        }
        let lim = 0.25 * self.skin * self.skin;
        s.iter()
            .zip(&self.reference)
            .any(|(a, b)| norm2(space.image(sub(*a, *b))) > lim)
    }

    pub fn pairs(&self) -> usize {
        self.partners.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn brute(space: &Space, s: &[V3], r: f64) -> Vec<(u32, u32)> {
        let mut out = vec![];
        for i in 0..s.len() {
            for j in i + 1..s.len() {
                if norm2(space.image(sub(s[j], s[i]))) < r * r {
                    out.push((i as u32, j as u32));
                }
            }
        }
        out
    }

    #[test]
    fn the_cell_list_equals_the_brute_force_list() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        for (l, n) in [([9.0, 9.0, 9.0], 300), ([8.5, 12.0, 30.0], 700), ([5.9, 5.9, 5.9], 40)] {
            let space = Space::new(l);
            // Sites anywhere, including outside [0, L).
            let s: Vec<V3> = (0..n)
                .map(|_| std::array::from_fn(|k| (rng.random::<f64>() * 3.0 - 1.0) * l[k]))
                .collect();
            let mut list = VerletList::new(0.3);
            list.build(&space, &s, 2.5);
            let mut got = vec![];
            for i in 0..n {
                for &j in &list.partners[list.start[i] as usize..list.start[i + 1] as usize] {
                    got.push((i as u32, j));
                }
            }
            assert_eq!(got, brute(&space, &s, 2.8), "box {l:?}");
        }
    }
}
