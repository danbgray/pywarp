//! Against the papers: Alcubierre (gr-qc/0009013), Pfenning and Ford (gr-qc/9702026).

use std::f64::consts::PI;
use warp_physics::{Jet, Local, Scenario, Settings, Wall, WallShape, SOLAR_MASS_METRES};

const SHAPES: [WallShape; 2] = [WallShape::Tanh, WallShape::Compact];

fn alcubierre(shape: WallShape, speed: f64, radius: f64, thickness: f64) -> Settings {
    Settings::new(Scenario::Alcubierre, shape, speed, radius, thickness).unwrap()
}

fn close(found: f64, expected: f64, share: f64) {
    assert!((found - expected).abs() <= share * expected.abs(), "{found} is not {expected}");
}

/// df/dr written out from each paper's wall, not taken from the crate.
fn slope(wall: Wall, r: f64) -> f64 {
    match wall.shape {
        WallShape::Tanh => {
            let s = 2.0 / wall.thickness;
            let sech2 = |u: f64| 1.0 - u.tanh().powi(2);
            s * (sech2(s * (r + wall.radius)) - sech2(s * (r - wall.radius)))
                / (2.0 * (s * wall.radius).tanh())
        }
        WallShape::Compact => {
            let width = 2.1875 * wall.thickness;
            let t = 2.0 * (r - wall.radius) / width;
            if t.abs() >= 1.0 { 0.0 } else { -(1.0 - t * t).powi(3) / wall.thickness }
        }
    }
}

/// The value pywarp's own tests use, from exact derivatives in SymPy: R 2, sigma 2,
/// v 1/2 at (0.75, 1.5, 1). Here every length is 50 times larger, which keeps the
/// wall within its limits and divides the energy density by 2,500.
#[test]
fn energy_density_matches_the_symbolic_calculation() {
    let wall = Wall { shape: WallShape::Tanh, radius: 100.0, thickness: 50.0 };
    let p = [37.5f64, 75.0, 50.0];
    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let [f, f1, f2] = wall.at(r);
    let still = Jet::constant(0.0);
    let along = 0.5 * (Jet::radial(p, f, f1, f2) - Jet::constant(1.0));
    let here = Local { b: Jet::constant(1.0), w: [along, still, still] };
    close(here.energy_density(), -0.0020849191683969485 / 2500.0, 1e-12);
}

#[test]
fn equations_12_and_19_hold_across_the_wall() {
    for shape in SHAPES {
        for thickness in [0.1, 5.0, 40.0] {
            let space = alcubierre(shape, 1.5, 100.0, thickness);
            for i in -12..=12 {
                let r = 100.0 + 0.09 * f64::from(i) * thickness;
                for p in [[0.6 * r, 0.8 * r, 0.0], [-0.48 * r, 0.36 * r, 0.8 * r]] {
                    let here = space.local(p);
                    let f1 = slope(space.wall(), r);
                    let off_axis = (p[1] * p[1] + p[2] * p[2]) / (r * r);
                    let rho = -(1.5f64.powi(2)) * off_axis * f1 * f1 / (32.0 * PI);
                    // Share of the peak: the thin wall's position is only known to rounding.
                    let peak = 1.0 / thickness;
                    assert!((here.stretching() - 1.5 * p[0] / r * f1).abs() < 1e-9 * peak);
                    assert!((here.energy_density() - rho).abs() < 1e-9 * peak * peak);
                }
            }
        }
    }
}

/// A slice through a resting black hole is curved and holds no energy: B = (1 + M/2r)^2.
#[test]
fn curved_empty_space_has_no_energy() {
    let p = [3.0, -4.0, 12.0];
    let r: f64 = 13.0;
    let u = 1.0 + 1.0 / (2.0 * r);
    let u1 = -1.0 / (2.0 * r * r);
    let b = Jet::radial(p, u * u, 2.0 * u * u1, 2.0 * u1 * u1 - 4.0 * u * u1 / r);
    let here = Local { b, w: [Jet::constant(0.0); 3] };
    assert!(here.energy_density().abs() < 1e-18, "{}", here.energy_density());
    // The parts that cancel are far larger than what is left.
    assert!(b.d[0].abs() > 1e-4);
}

/// A closed universe of radius 1, at rest: B = 2 / (1 + r^2), energy density 3 / (8 pi).
#[test]
fn closed_space_has_the_energy_of_its_curvature() {
    let p = [0.7f64, -1.1, 0.4];
    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let u = 1.0 + r * r;
    let b = Jet::radial(p, 2.0 / u, -4.0 * r / (u * u), (12.0 * r * r - 4.0) / u.powi(3));
    let here = Local { b, w: [Jet::constant(0.0); 3] };
    close(here.energy_density(), 3.0 / (8.0 * PI), 1e-12);
}

/// Flat space, evenly growing at rate H while it drifts at U, written in the
/// coordinates x / r^2. There B = 1 / r^2 and the flow is bent, but nothing
/// physical changes: stretching 3 H, energy density 3 H^2 / (8 pi).
#[test]
fn curved_coordinates_do_not_change_the_answer() {
    let (x, u, growth) = ([0.7f64, -1.1, 0.4], [0.3, 0.5, -0.2], 0.25);
    let r2: f64 = x.iter().map(|c| c * c).sum();
    let r = r2.sqrt();
    let xu: f64 = (0..3).map(|i| x[i] * u[i]).sum();
    let mut w = [Jet::constant(0.0); 3];
    for i in 0..3 {
        w[i].v = r2 * u[i] - 2.0 * x[i] * xu - growth * x[i];
        for j in 0..3 {
            let same = if i == j { 2.0 * xu + growth } else { 0.0 };
            w[i].d[j] = 2.0 * x[j] * u[i] - 2.0 * x[i] * u[j] - same;
        }
    }
    let b = Jet::radial(x, 1.0 / r2, -2.0 / (r * r2), 6.0 / (r2 * r2));
    let here = Local { b, w };
    close(here.stretching(), 0.75, 1e-12);
    close(here.energy_density(), 3.0 * 0.0625 / (8.0 * PI), 1e-12);
}

#[test]
fn total_matches_pfenning_and_ford() {
    for shape in SHAPES {
        for (radius, share) in [(10.0, 0.001), (100.0, 0.01), (100.0, 0.2), (1000.0, 0.4)] {
            let space = alcubierre(shape, 1.0, radius, share * radius);
            // Equation 26, by Simpson's rule over the whole bubble.
            let (from, to) = ((radius * (1.0 - 12.0 * share)).max(0.0), radius * (1.0 + 12.0 * share));
            let n = 200_000;
            let step = (to - from) / f64::from(n);
            let sum: f64 = (0..=n)
                .map(|i| {
                    let r = from + step * f64::from(i);
                    let weight = if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
                    weight * (r * slope(space.wall(), r)).powi(2)
                })
                .sum();
            let total = space.total();
            close(total.net, -sum * step / 36.0, 1e-9);
            assert_eq!((total.positive, total.net), (0.0, total.negative));
        }
    }
}

/// The figures in the design: 100 m radius, 1 m wall, at the speed of light.
#[test]
fn totals_in_solar_masses() {
    let total = |shape| alcubierre(shape, 1.0, 100.0, 1.0).total().net / SOLAR_MASS_METRES;
    assert!((total(WallShape::Tanh) + 0.38).abs() < 0.005);
    assert!((total(WallShape::Compact) + 0.42).abs() < 0.005);
    // A thin tanh wall has a closed form: -v^2 R^2 / (18 D).
    close(alcubierre(WallShape::Tanh, 0.5, 100.0, 0.1).total().net, -2500.0 / 1.8, 1e-5);
}

#[test]
fn flat_space_is_exactly_flat() {
    let space = Settings::new(Scenario::Flat, WallShape::Tanh, 3.0, 100.0, 20.0).unwrap();
    for p in [[0.0; 3], [100.0, 0.0, 0.0], [3.0, -70.0, 71.0]] {
        assert_eq!(space.local(p).stretching(), 0.0);
        assert_eq!(space.local(p).energy_density(), 0.0);
    }
    let total = space.total();
    assert_eq!((total.net, total.positive, total.negative), (0.0, 0.0, 0.0));
}
