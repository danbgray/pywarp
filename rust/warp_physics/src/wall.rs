#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallShape {
    /// Alcubierre's equation 6 (gr-qc/0009013), with sigma = 2 / thickness.
    Tanh,
    /// A degree-7 step: exactly 1 inside and 0 outside, with smooth curvature.
    Compact,
}

/// The bubble's wall: `f` is 1 inside and 0 outside. `thickness` is 1 divided
/// by the steepest slope of `f`, whatever the shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    pub shape: WallShape,
    pub radius: f64,
    pub thickness: f64,
}

impl Wall {
    /// `f` and its first 2 derivatives at distance `r` from the centre.
    pub fn at(&self, r: f64) -> [f64; 3] {
        match self.shape {
            WallShape::Tanh => self.tanh(r),
            WallShape::Compact => self.compact(r),
        }
    }

    /// The distances between which `f` changes. Outside them its slope is 0 to rounding.
    pub fn span(&self) -> (f64, f64) {
        let half = match self.shape {
            WallShape::Tanh => 10.0 * self.thickness,
            WallShape::Compact => 0.5 * self.compact_width(),
        };
        ((self.radius - half).max(0.0), self.radius + half)
    }

    fn compact_width(&self) -> f64 {
        35.0 / 16.0 * self.thickness
    }

    fn tanh(&self, r: f64) -> [f64; 3] {
        let s = 2.0 / self.thickness;
        // Close to the centre the slope is a difference of near-equal numbers,
        // so use its straight-line limit there.
        let near_centre = s * r < 1e-5;
        let at = if near_centre { 0.0 } else { r };
        let (a, b) = (s * (at + self.radius), s * (at - self.radius));
        let sech2 = |u: f64| 1.0 / (u.cosh() * u.cosh());
        let scale = 1.0 / (2.0 * (s * self.radius).tanh());
        let f = scale * (a.tanh() - b.tanh());
        let f1 = scale * s * (sech2(a) - sech2(b));
        let f2 = scale * s * s * 2.0 * (b.tanh() * sech2(b) - a.tanh() * sech2(a));
        if near_centre { [f, f2 * r, f2] } else { [f, f1, f2] }
    }

    fn compact(&self, r: f64) -> [f64; 3] {
        let width = self.compact_width();
        let u = (r - self.radius) / width + 0.5;
        if u <= 0.0 {
            return [1.0, 0.0, 0.0];
        }
        if u >= 1.0 {
            return [0.0, 0.0, 0.0];
        }
        let rest = 1.0 - u;
        let step = u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)));
        [
            1.0 - step,
            -140.0 * (u * rest).powi(3) / width,
            -420.0 * (u * rest).powi(2) * (1.0 - 2.0 * u) / (width * width),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPES: [WallShape; 2] = [WallShape::Tanh, WallShape::Compact];

    fn wall(shape: WallShape, thickness: f64) -> Wall {
        Wall { shape, radius: 100.0, thickness }
    }

    #[test]
    fn inside_is_1_and_outside_is_0() {
        for shape in SHAPES {
            let w = wall(shape, 5.0);
            assert!((w.at(0.0)[0] - 1.0).abs() < 1e-12);
            assert!((w.at(100.0)[0] - 0.5).abs() < 1e-12);
            assert!(w.at(200.0)[0].abs() < 1e-12);
        }
        let w = wall(WallShape::Compact, 16.0); // 35 wide, so from 82.5 to 117.5
        assert_eq!((w.at(82.5), w.at(117.5)), ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
        assert!(w.at(82.6)[1] < 0.0 && w.at(117.4)[1] < 0.0);
    }

    #[test]
    fn steepest_slope_is_1_over_the_thickness() {
        for shape in SHAPES {
            for thickness in [0.1, 1.0, 20.0] {
                let w = wall(shape, thickness);
                let (from, to) = w.span();
                let steepest = (0..=200_000)
                    .map(|i| -w.at(from + (to - from) * f64::from(i) / 200_000.0)[1])
                    .fold(0.0, f64::max);
                assert!((steepest * thickness - 1.0).abs() < 1e-6, "{shape:?} {thickness}");
            }
        }
    }

    #[test]
    fn derivatives_match_central_differences() {
        for shape in SHAPES {
            for thickness in [1.0, 40.0] {
                let w = wall(shape, thickness);
                let step = 1e-4 * thickness;
                for i in -20..=20 {
                    let r = 100.0 + 0.1 * f64::from(i) * thickness;
                    let (before, here, after) = (w.at(r - step), w.at(r), w.at(r + step));
                    for k in 0..2 {
                        let slope = (after[k] - before[k]) / (2.0 * step);
                        let size = thickness.powi(k as i32 + 1);
                        assert!((slope - here[k + 1]).abs() * size < 1e-6, "{shape:?} {r} {k}");
                    }
                }
            }
        }
    }

    /// The thickest wall has a tail that reaches the ship.
    #[test]
    fn slope_is_smooth_at_the_centre() {
        let w = wall(WallShape::Tanh, 40.0);
        assert_eq!(w.at(0.0)[1], 0.0);
        let curve = w.at(0.0)[2];
        assert!(curve < 0.0);
        for r in [1e-12, 1e-6, 1.9e-4, 2.1e-4, 1e-3] {
            assert!((w.at(r)[1] / r / curve - 1.0).abs() < 1e-7, "{r}");
        }
    }
}
