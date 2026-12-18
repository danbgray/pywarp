use std::time::Instant;
use warp_physics::{Scenario, Settings, WallShape};
fn main() {
    for (speed, thickness) in [(0.5, 20.0), (2.0, 20.0), (4.8, 20.0)] {
        let s = Settings::new(Scenario::Alcubierre, WallShape::Tanh, speed, 100.0, thickness).unwrap();
        for angle in [0.6, 2.4] {
            let t = Instant::now();
            let (mut dark, n) = (0, 64);
            for j in 0..n {
                for i in 0..n {
                    let (r, u) = (-2.0 + 4.0 * i as f64 / 63.0, 2.0 - 4.0 * j as f64 / 63.0);
                    if s.seen(angle, r, u).is_none() {
                        dark += 1;
                    }
                }
            }
            println!("v {speed} angle {angle}: {} ms, {dark} dark of {}", t.elapsed().as_millis(), n * n);
        }
    }
}
