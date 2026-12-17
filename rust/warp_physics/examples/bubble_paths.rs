//! The numbers behind `films/bubble.py`: where free-floating markers and a flash
//! of light go as one Alcubierre bubble passes, seen from home.
//!
//!     cargo run --release --example bubble_paths -- films/build
//!
//! Lengths are in bubble radii and times in radii of light travel. The ship
//! leaves x = 0 at time 0; space flows at `W + speed` seen from home.

use std::{env, fs, io, path::Path};

use warp_physics::{Scenario, Settings, WallShape, SOLAR_MASS_METRES};

const RADIUS: f64 = 100.0;
const THICKNESS: f64 = 20.0;
const SPEED: f64 = 2.0;
const END: f64 = 6.0;
const FRAMES: usize = 601;
const STEPS: usize = 10; // between 2 frames
const LINES: (f64, f64, usize) = (-10.0, 16.0, 105);
const ROWS: (f64, f64, usize) = (0.0, 2.0, 321); // space further out stays put, and the other half mirrors this one
const FIELD: (f64, usize) = (2.0, 801);

fn at((from, to, n): (f64, f64, usize), i: usize) -> f64 {
    from + (to - from) * i as f64 / (n - 1) as f64
}

/// Where something is at every frame: it moves with space, plus `own` times light speed.
fn path(space: &Settings, x: f64, y: f64, own: f64) -> Vec<f32> {
    let speed = |t: f64, x: f64| {
        let p = [(x - SPEED * t) * RADIUS, y * RADIUS, 0.0];
        space.local(p).w[0].v + SPEED + own
    };
    let h = END / ((FRAMES - 1) * STEPS) as f64;
    let (mut x, mut out) = (x, vec![x as f32]);
    for k in 0..(FRAMES - 1) * STEPS {
        let t = k as f64 * h;
        let a = speed(t, x);
        let b = speed(t + h / 2.0, x + h / 2.0 * a);
        let c = speed(t + h / 2.0, x + h / 2.0 * b);
        let d = speed(t + h, x + h * c);
        x += h / 6.0 * (a + 2.0 * b + 2.0 * c + d);
        if (k + 1) % STEPS == 0 {
            out.push(x as f32);
        }
    }
    out
}

fn save(dir: &Path, name: &str, values: &[f32]) -> io::Result<()> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(dir.join(name), bytes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = env::args().nth(1).ok_or("say which folder to write to")?;
    let dir = Path::new(&dir);
    fs::create_dir_all(dir)?;
    let space = Settings::new(
        Scenario::Alcubierre,
        WallShape::Tanh,
        SPEED,
        RADIUS,
        THICKNESS,
    )?;

    // markers[line][row][frame]
    let mut markers = Vec::new();
    for line in 0..LINES.2 {
        for row in 0..ROWS.2 {
            markers.extend(path(&space, at(LINES, line), at(ROWS, row), 0.0));
        }
    }
    save(dir, "markers.f32", &markers)?;
    save(dir, "ship.f32", &path(&space, 0.0, 0.0, 0.0))?;
    save(dir, "flash.f32", &path(&space, 0.0, 0.0, 1.0))?;

    // stretching (1/m), then energy density (1/m^2), each [row][column] around the ship
    let side = (-FIELD.0, FIELD.0, FIELD.1);
    let (mut stretching, mut energy) = (Vec::new(), Vec::new());
    for row in 0..FIELD.1 {
        for column in 0..FIELD.1 {
            let here = space.local([at(side, column) * RADIUS, at(side, row) * RADIUS, 0.0]);
            stretching.push(here.stretching() as f32);
            energy.push(here.energy_density() as f32);
        }
    }
    save(dir, "stretching.f32", &stretching)?;
    save(dir, "energy.f32", &energy)?;

    let total = space.total();
    let facts = format!(
        r#"{{"radius_m": {RADIUS}, "thickness_m": {THICKNESS}, "speed": {SPEED}, "end": {END}, "frames": {FRAMES},
 "lines": [{}, {}, {}], "rows": [{}, {}, {}], "field": [{}, {}],
 "solar_masses": {}, "positive_solar_masses": {}}}
"#,
        LINES.0,
        LINES.1,
        LINES.2,
        ROWS.0,
        ROWS.1,
        ROWS.2,
        FIELD.0,
        FIELD.1,
        (total.positive + total.negative) / SOLAR_MASS_METRES,
        total.positive / SOLAR_MASS_METRES,
    );
    fs::write(dir.join("facts.json"), facts)?;
    Ok(())
}
