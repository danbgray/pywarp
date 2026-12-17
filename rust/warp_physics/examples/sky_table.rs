//! Prints what the crew sees, for `films/check_sky.py`:
//! `cargo run --release --example sky_table -- speed thickness rays [compact]`
use warp_physics::{Scenario, Settings, WallShape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args.get(i).ok_or("speed, thickness, rays")?.parse::<f64>().map_err(|_| "not a number");
    let shape = if args.len() > 3 { WallShape::Compact } else { WallShape::Tanh };
    let space = Settings::new(Scenario::Alcubierre, shape, n(0)?, 100.0, n(1)?)?;
    let rays = n(2)? as usize;
    for i in 0..rays {
        let angle = std::f64::consts::PI * i as f64 / (rays - 1) as f64;
        match space.look(angle) {
            Some(ray) => println!("{angle} {} {}", ray.from, ray.shift),
            None => println!("{angle} nan nan"),
        }
    }
    Ok(())
}
