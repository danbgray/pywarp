use std::ops::{Add, Mul, Sub};

/// A value at a point of space, with its exact gradient and second derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet {
    pub v: f64,
    pub d: [f64; 3],
    pub h: [[f64; 3]; 3],
}

impl Jet {
    pub const fn constant(v: f64) -> Self {
        Jet { v, d: [0.0; 3], h: [[0.0; 3]; 3] }
    }

    /// A function of the distance `r` from the origin, from its value and its
    /// first 2 derivatives in `r`. At `r = 0`, `f1 / r` is its limit, `f2`.
    pub fn radial(p: [f64; 3], f: f64, f1: f64, f2: f64) -> Self {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let (slope_over_r, unit) = if r > 0.0 {
            (f1 / r, [p[0] / r, p[1] / r, p[2] / r])
        } else {
            (f2, [0.0; 3])
        };
        let mut out = Jet::constant(f);
        for i in 0..3 {
            out.d[i] = f1 * unit[i];
            for j in 0..3 {
                let along = (f2 - slope_over_r) * unit[i] * unit[j];
                out.h[i][j] = if i == j { slope_over_r + along } else { along };
            }
        }
        out
    }

    fn zip(self, other: Jet, op: impl Fn(f64, f64) -> f64) -> Jet {
        let mut out = Jet::constant(op(self.v, other.v));
        for i in 0..3 {
            out.d[i] = op(self.d[i], other.d[i]);
            for j in 0..3 {
                out.h[i][j] = op(self.h[i][j], other.h[i][j]);
            }
        }
        out
    }
}

impl Add for Jet {
    type Output = Jet;
    fn add(self, other: Jet) -> Jet {
        self.zip(other, |a, b| a + b)
    }
}

impl Sub for Jet {
    type Output = Jet;
    fn sub(self, other: Jet) -> Jet {
        self.zip(other, |a, b| a - b)
    }
}

impl Mul<Jet> for f64 {
    type Output = Jet;
    fn mul(self, jet: Jet) -> Jet {
        jet.zip(jet, |a, _| self * a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f = r^4 + 3 r^2, whose derivatives in x, y, z are polynomials.
    #[test]
    fn radial_derivatives_are_exact() {
        for p in [[0.3, -1.2, 0.7], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]] {
            let r2: f64 = p.iter().map(|c| c * c).sum();
            let r = r2.sqrt();
            let jet = Jet::radial(p, r2 * r2 + 3.0 * r2, 4.0 * r * r2 + 6.0 * r, 12.0 * r2 + 6.0);
            for i in 0..3 {
                assert!((jet.d[i] - (4.0 * r2 + 6.0) * p[i]).abs() < 1e-12);
                for j in 0..3 {
                    let same = if i == j { 4.0 * r2 + 6.0 } else { 0.0 };
                    assert!((jet.h[i][j] - same - 8.0 * p[i] * p[j]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn arithmetic_acts_on_every_part() {
        let a = Jet::radial([1.0, 2.0, 2.0], 9.0, 6.0, 2.0);
        assert_eq!(a + a, 2.0 * a);
        assert_eq!(a - a, Jet::constant(0.0));
    }
}
