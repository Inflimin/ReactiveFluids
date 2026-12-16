//! Small fixed-size vector helpers (`[f64; 3]`).

pub type V3 = [f64; 3];

#[inline(always)]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a + s b`.
#[inline(always)]
pub fn axpy(a: V3, s: f64, b: V3) -> V3 {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

#[inline(always)]
pub fn norm2(a: V3) -> f64 {
    dot(a, a)
}

#[inline(always)]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// `a` with its component along the unit vector `u` removed.
#[inline(always)]
pub fn perp(a: V3, u: V3) -> V3 {
    axpy(a, -dot(a, u), u)
}

/// Rotate the unit vector `u` about the axis `w` by the angle `|w| t`
/// (Rodrigues; `w` perpendicular to `u` keeps `u` unit and `u.w = 0`).
#[inline]
pub fn rotate(u: V3, w: V3, t: f64) -> V3 {
    let om = norm(w);
    let phi = om * t;
    if om == 0.0 || phi == 0.0 {
        return u;
    }
    let k = scale(w, 1.0 / om);
    let (s, c) = phi.sin_cos();
    let kxu = cross(k, u);
    let ku = dot(k, u);
    [
        u[0] * c + kxu[0] * s + k[0] * ku * (1.0 - c),
        u[1] * c + kxu[1] * s + k[1] * ku * (1.0 - c),
        u[2] * c + kxu[2] * s + k[2] * ku * (1.0 - c),
    ]
}

/// The outer product `a b^T`, row-major.
#[inline(always)]
pub fn outer(a: V3, b: V3) -> [f64; 9] {
    [
        a[0] * b[0], a[0] * b[1], a[0] * b[2],
        a[1] * b[0], a[1] * b[1], a[1] * b[2],
        a[2] * b[0], a[2] * b[1], a[2] * b[2],
    ]
}
