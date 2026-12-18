use std::f64::consts::PI;

use crate::Settings;

/// Where the light seen in one direction from the ship came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// The star's true direction, as an angle from the way ahead, in radians.
    pub from: f64,
    /// The frequency seen divided by the frequency sent: above 1 is bluer.
    pub shift: f64,
}

/// Past this, light has been squeezed by e^40 against the front of its own
/// horizon: it never came from outside.
const TRAPPED: f64 = 40.0;
const MOST_STEPS: usize = 20_000;

impl Settings {
    /// Follows the light seen at `angle` from the way ahead back out of the
    /// bubble. `None` is a dark direction: no light from outside arrives there.
    ///
    /// In the bubble's own frame light obeys `H = |p| + p . W`, which stays the
    /// same along a ray. Lengths are in bubble radii; `turn` is the direction
    /// the light moves in and `squeeze` the logarithm of its energy there.
    pub fn look(&self, angle: f64) -> Option<Ray> {
        let radius = self.wall().radius;
        let edge = self.wall().span().1 / radius;
        let back = |[x, y, turn, _]: [f64; 4]| {
            let w = self.local([x * radius, y * radius, 0.0]).w[0];
            let (gx, gy) = (w.d[0] * radius, w.d[1] * radius);
            let (sin, cos) = turn.sin_cos();
            [-(cos + w.v), -sin, cos * (cos * gy - sin * gx), cos * (cos * gx + sin * gy)]
        };
        let mut at = [0.0, 0.0, angle + PI, 0.0];
        let mut step = 0.01;
        for _ in 0..MOST_STEPS {
            let (next, error) = dormand_prince(back, at, step, 1e-10);
            if error <= 1.0 {
                at = next;
                if at[3] > TRAPPED {
                    return None;
                }
                let [x, y, turn, squeeze] = at;
                let leaving = x * back(at)[0] + y * back(at)[1] > 0.0;
                if leaving && x.hypot(y) >= edge {
                    let from = (turn - PI).rem_euclid(2.0 * PI);
                    return Some(Ray { from: from.min(2.0 * PI - from), shift: (-squeeze).exp() });
                }
            }
            step *= (0.9 * error.max(1e-10).powf(-0.2)).clamp(0.2, 4.0);
        }
        None
    }
}

/// 1 step of the Dormand-Prince 5(4) method, and its error against `tolerance`.
pub(crate) fn dormand_prince<const N: usize>(
    f: impl Fn([f64; N]) -> [f64; N],
    y: [f64; N],
    h: f64,
    tolerance: f64,
) -> ([f64; N], f64) {
    const A: [&[f64]; 6] = [
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
        &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
    ];
    const E: [f64; 7] = [
        71.0 / 57600.0,
        0.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];
    let along = |k: &[[f64; N]], weights: &[f64]| {
        let mut sum = [0.0; N];
        for (slope, weight) in k.iter().zip(weights) {
            for i in 0..N {
                sum[i] += h * weight * slope[i];
            }
        }
        sum
    };
    let plus = |d: [f64; N]| std::array::from_fn(|i| y[i] + d[i]);
    let mut k = [[0.0; N]; 7];
    k[0] = f(y);
    for i in 0..6 {
        k[i + 1] = f(plus(along(&k[..=i], A[i])));
    }
    let off = along(&k, &E);
    let error = off.iter().fold(0.0_f64, |most, e| most.max(e.abs())) / tolerance;
    (plus(along(&k[..6], A[5])), if error.is_finite() { error } else { 1e9 })
}
