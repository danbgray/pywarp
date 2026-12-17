use std::f64::consts::PI;

use crate::{Scenario, Settings};

/// The Sun's mass as a length, `G M / c^2`, from the IAU nominal value of `G M`.
pub const SOLAR_MASS_METRES: f64 = 1.327_124_4e20 / (299_792_458.0 * 299_792_458.0);
/// `c^2 / G`: kilograms in 1 metre of mass.
pub const KG_PER_METRE: f64 = 299_792_458.0 * 299_792_458.0 / 6.674_30e-11;

/// Energy over all of space, as a mass in metres.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Total {
    pub net: f64,
    pub positive: f64,
    pub negative: f64,
}

/// 8-point Gauss-Legendre: positions and weights on either side of the middle.
const GAUSS: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362_0),
    (0.525_532_409_916_329_0, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// Calls `visit(position, weight)` for an integral from `from` to `to`.
fn integrate(from: f64, to: f64, panels: u32, mut visit: impl FnMut(f64, f64)) {
    let half = 0.5 * (to - from) / f64::from(panels);
    for panel in 0..panels {
        let middle = from + half * f64::from(2 * panel + 1);
        for (x, weight) in GAUSS {
            visit(middle - half * x, half * weight);
            visit(middle + half * x, half * weight);
        }
    }
}

impl Settings {
    /// The energy density added up over space, with its volume: `rho B^3`.
    ///
    /// Every sample falls where the wall is, however thin, so the result does
    /// not depend on a picture's resolution.
    pub fn total(&self) -> Total {
        let mut total = Total::default();
        if self.scenario() == Scenario::Flat {
            return total;
        }
        let (from, to) = self.wall().span();
        integrate(from, to, 48, |r, dr| {
            integrate(-1.0, 1.0, 2, |cosine, dcos| {
                let sine = (1.0 - cosine * cosine).sqrt();
                let here = self.local([r * cosine, r * sine, 0.0]);
                let energy = here.energy_density() * here.b.v.powi(3);
                let part = 2.0 * PI * r * r * energy * dr * dcos;
                if part > 0.0 {
                    total.positive += part;
                } else {
                    total.negative += part;
                }
            });
        });
        total.net = total.positive + total.negative;
        total
    }
}
