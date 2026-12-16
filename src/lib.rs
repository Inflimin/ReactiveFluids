//! Molecular dynamics of a reversibly dimerising fluid, `2A <=> A2`,
//! with the single-bond patchy Lennard-Jones potential of T. J. H. Vlugt.
//!
//! The force field ([`potential`], [`forces`]) acts on interaction sites
//! carrying a patch vector `n`; the integrators of [`engine`] map site
//! forces and patch gradients onto their own degrees of freedom.

pub mod correlator;
pub mod engine;
pub mod forces;
pub mod init;
pub mod kinetics;
pub mod nemd;
pub mod neighbor;
pub mod order_n;
pub mod potential;
pub mod run;
pub mod space;
pub mod vec3;
