//! What a camera outside sees through the bubble, against what can be worked out by hand.
use std::f64::consts::PI;

use warp_physics::{Scenario, Settings, WallShape};

fn bubble(shape: WallShape, speed: f64, thickness: f64) -> Settings {
    Settings::new(Scenario::Alcubierre, shape, speed, 100.0, thickness).unwrap()
}

fn each(mut check: impl FnMut(f64, &Settings)) {
    for shape in [WallShape::Tanh, WallShape::Compact] {
        for speed in [0.1, 0.5, 0.9, 1.5, 3.0] {
            for thickness in [5.0, 20.0, 40.0] {
                check(speed, &bubble(shape, speed, thickness));
            }
        }
    }
}

const PLACES: [(f64, f64); 7] =
    [(0.0, 0.0), (0.3, 0.2), (-0.6, 0.6), (0.9, -0.1), (-1.1, 0.0), (0.2, 1.05), (1.6, 0.4)];

fn turned(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos()
}

#[test]
fn seen_from_the_side_nothing_bends() {
    // Exactly square, p_x starts at cos(pi/2), about 6e-17. Faster bubbles with thin walls grow
    // that by e^25 or more, so they are left out here: the rule itself has no exceptions.
    each(|speed, space| {
        if speed > 1.5 {
            return;
        }
        for (right, up) in PLACES {
            let seen = space.seen(PI / 2.0, right, up).unwrap();
            assert!(turned(seen.from, [0.0, 0.0, -1.0]) < 1e-6, "{space:?} {right} {up}: {seen:?}");
            assert!((seen.shift - 1.0).abs() < 1e-6, "{space:?} {right} {up}: {seen:?}");
        }
    });
}

#[test]
fn a_still_bubble_bends_nothing() {
    for space in [
        bubble(WallShape::Tanh, 0.0, 20.0),
        Settings::new(Scenario::Flat, WallShape::Tanh, 3.0, 100.0, 20.0).unwrap(),
    ] {
        for i in 1..12 {
            let angle = PI * f64::from(i) / 12.0;
            let behind = [-angle.cos(), 0.0, -angle.sin()];
            for (right, up) in PLACES {
                let seen = space.seen(angle, right, up).unwrap();
                assert!(turned(seen.from, behind) < 1e-9 && (seen.shift - 1.0).abs() < 1e-9);
            }
        }
    }
}

/// `H` is the same at both ends: `1 - v cos(angle)` at the camera, `|p| (1 + v from_x)` where the light began.
#[test]
fn the_shift_keeps_the_bubbles_energy() {
    each(|speed, space| {
        for angle in [0.4, 1.0, 2.2, 2.9] {
            for (right, up) in PLACES {
                if let Some(seen) = space.seen(angle, right, up) {
                    let want = (1.0 + speed * seen.from[0]) / (1.0 - speed * angle.cos());
                    assert!(
                        (seen.shift - want).abs() < 1e-6 * want.max(1.0),
                        "{space:?} {angle} {right} {up}: {seen:?}, want {want}"
                    );
                }
            }
        }
    });
}

#[test]
fn up_and_down_are_mirrors() {
    each(|_, space| {
        for (right, up) in PLACES {
            let (a, b) = (space.seen(2.3, right, up), space.seen(2.3, right, -up));
            match (a, b) {
                (Some(a), Some(b)) => {
                    assert!(
                        (a.from[0] - b.from[0]).abs() < 1e-7
                            && (a.from[1] + b.from[1]).abs() < 1e-7
                            && (a.from[2] - b.from[2]).abs() < 1e-7
                    );
                }
                (None, None) => {}
                _ => panic!("{space:?} {right} {up}: one side dark, the other not"),
            }
        }
    });
}

/// Values from an independent trace (scipy's solve_ivp, rtol 1e-9) of the same equations.
#[test]
fn it_agrees_with_an_independent_trace() {
    let space = bubble(WallShape::Tanh, 0.5, 20.0);
    let angle = PI / 6.0;
    let behind = [-angle.cos(), 0.0, -angle.sin()];
    for (right, up, degrees) in [(0.0, 0.0, 54.3), (-0.6, 0.6, 40.8), (0.6, 0.0, 11.9)] {
        let seen = space.seen(angle, right, up).unwrap();
        let got = turned(seen.from, behind).to_degrees();
        assert!((got - degrees).abs() < 0.06, "{right} {up}: {got:.2} degrees, want {degrees}");
    }
}
