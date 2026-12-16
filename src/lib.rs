//! Molecular dynamics of a reversibly dimerising fluid, `2A <=> A2`,
//! with the single-bond patchy Lennard-Jones potential of T. J. H. Vlugt.
//!
//! The force field ([`potential`], [`forces`]) acts on interaction sites
//! carrying a patch vector `n`. Integrators map site forces and patch
//! gradients onto their own degrees of freedom.

pub mod correlator;
pub mod potential;
