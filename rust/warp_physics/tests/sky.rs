//! What the crew sees, against what can be worked out by hand.
use std::f64::consts::PI;

use warp_physics::{Scenario, Settings, WallShape};

fn bubble(shape: WallShape, speed: f64, thickness: f64) -> Settings {
    Settings::new(Scenario::Alcubierre, shape, speed, 100.0, thickness).unwrap()
}

fn each(mut check: impl FnMut(f64, &Settings)) {
    for shape in [WallShape::Tanh, WallShape::Compact] {
        for speed in [0.1, 0.9, 1.0, 1.5, 5.0, 10.0] {
            for thickness in [0.1, 5.0, 40.0] {
                check(speed, &bubble(shape, speed, thickness));
            }
        }
    }
}

#[test]
fn a_still_ship_sees_the_true_sky() {
    for space in [
        bubble(WallShape::Tanh, 0.0, 20.0),
        Settings::new(Scenario::Flat, WallShape::Tanh, 3.0, 100.0, 20.0).unwrap(),
    ] {
        for i in 0..=36 {
            let angle = PI * f64::from(i) / 36.0;
            let ray = space.look(angle).unwrap();
            assert!((ray.from - angle).abs() < 1e-9 && (ray.shift - 1.0).abs() < 1e-9);
        }
    }
}

#[test]
fn a_colour_shift_is_1_plus_v_cos_a() {
    each(|speed, space| {
        for i in 0..36 {
            if let Some(ray) = space.look(PI * f64::from(i) / 36.0) {
                let want = 1.0 + speed * ray.from.cos();
                assert!((ray.shift - want).abs() < 1e-6, "{space:?} {i}: {ray:?}, want {want}");
            }
        }
    });
}

#[test]
fn stars_keep_their_order_and_the_dark_part_is_behind() {
    each(|speed, space| {
        let limit = (-1.0 / speed).max(-1.0).acos();
        let mut last = -1.0;
        let mut dark = false;
        for i in 0..=180 {
            match space.look(PI * f64::from(i) / 180.0) {
                Some(ray) => {
                    assert!(!dark, "light from behind the dark: {space:?} {i}");
                    assert!(ray.from > last - 1e-7 && ray.from < limit + 1e-2, "{space:?} {i}");
                    last = ray.from;
                }
                None => dark = true,
            }
        }
        // whatever is behind the last ray seen is too faint to matter: at most 2% of its energy arrives
        assert!(1.0 + speed * last.cos() < (1.0 - speed).max(0.0) + 0.02, "{space:?} {last}");
    });
}
