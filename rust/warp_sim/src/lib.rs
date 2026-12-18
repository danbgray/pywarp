//! The simulator's wasm: plain functions over this module's own memory.
//!
//! The page writes settings and points here, calls a function, and reads the
//! answer from the same place. There is no generated glue to keep in step.
//! Every function that can fail returns a status: [`DONE`], [`BAD_SETTINGS`]
//! or [`BAD_REQUEST`]. After anything but `DONE` there is no answer to read.
//!
//! A pointer from [`points`] is good until the next call to it. That call can
//! also grow the memory, so the page must look at `memory.buffer` again.

use std::cell::UnsafeCell;

use warp_physics::{Scenario, Settings, WallShape};

pub const DONE: u32 = 0;
pub const BAD_SETTINGS: u32 = 1;
pub const BAD_REQUEST: u32 = 2;

const MOST_POINTS: u32 = 1_000_000;

struct State {
    /// Scenario, wall shape, speed, radius, wall thickness.
    settings: [f64; 5],
    buffer: Vec<f64>,
}

struct Shared(UnsafeCell<State>);

// SAFETY: a wasm module without threads runs 1 call at a time, and no function
// here calls back into the page.
unsafe impl Sync for Shared {}

static STATE: Shared =
    Shared(UnsafeCell::new(State { settings: [f64::NAN; 5], buffer: Vec::new() }));

#[allow(clippy::mut_from_ref)]
fn state() -> &'static mut State {
    // SAFETY: see `Shared`. Each exported function takes this once.
    unsafe { &mut *STATE.0.get() }
}

impl State {
    fn read(&self) -> Option<Settings> {
        let [scenario, shape, speed, radius, thickness] = self.settings;
        let scenario = match scenario {
            0.0 => Scenario::Flat,
            1.0 => Scenario::Alcubierre,
            _ => return None,
        };
        let shape = match shape {
            0.0 => WallShape::Tanh,
            1.0 => WallShape::Compact,
            _ => return None,
        };
        Settings::new(scenario, shape, speed, radius, thickness).ok()
    }
}

/// Goes up when anything here changes meaning. The page refuses one it does not know.
#[no_mangle]
pub extern "C" fn abi() -> u32 {
    3
}

/// Where the page writes the 5 settings: scenario (0 flat, 1 Alcubierre), wall
/// (0 tanh, 1 compact), speed in c, radius and wall thickness in metres.
#[no_mangle]
pub extern "C" fn settings() -> *mut f64 {
    state().settings.as_mut_ptr()
}

/// Room for `n` points, 2 numbers each, or 0 if that is too many.
#[no_mangle]
pub extern "C" fn points(n: u32) -> *mut f64 {
    if n == 0 || n > MOST_POINTS {
        return std::ptr::null_mut();
    }
    let buffer = &mut state().buffer;
    let needed = (2 * n as usize).max(3);
    if buffer.len() < needed {
        if buffer.try_reserve_exact(needed - buffer.len()).is_err() {
            return std::ptr::null_mut();
        }
        buffer.resize(needed, 0.0);
    }
    buffer.as_mut_ptr()
}

/// Writes `n` distances from 0 to `outer` metres, packed into the wall.
#[no_mangle]
pub extern "C" fn rings(n: u32, outer: f64) -> u32 {
    let state = state();
    let Some(settings) = state.read() else { return BAD_SETTINGS };
    if n as usize > state.buffer.len() {
        return BAD_REQUEST;
    }
    let Some(rings) = settings.rings(n as usize, outer) else { return BAD_REQUEST };
    state.buffer[..rings.len()].copy_from_slice(&rings);
    DONE
}

/// Reads `n` points as (x, distance from the axis) and writes `n` values over
/// the front of them. Kind 0 is stretching in 1/m, 1 is energy density in 1/m^2.
#[no_mangle]
pub extern "C" fn field(kind: u32, n: u32) -> u32 {
    let state = state();
    let Some(settings) = state.read() else { return BAD_SETTINGS };
    let n = n as usize;
    if kind > 1 || n == 0 || n > state.buffer.len() / 2 {
        return BAD_REQUEST;
    }
    for i in 0..n {
        let here = settings.local([state.buffer[2 * i], state.buffer[2 * i + 1], 0.0]);
        state.buffer[i] = if kind == 0 { here.stretching() } else { here.energy_density() };
    }
    DONE
}

/// Writes the net, positive and negative totals, as masses in metres.
#[no_mangle]
pub extern "C" fn total() -> u32 {
    let state = state();
    let Some(settings) = state.read() else { return BAD_SETTINGS };
    if state.buffer.len() < 3 {
        return BAD_REQUEST;
    }
    let total = settings.total();
    state.buffer[..3].copy_from_slice(&[total.net, total.positive, total.negative]);
    DONE
}

/// What the crew sees in `n` directions, even steps from ahead (0) to behind (pi).
/// Writes 2 numbers each: the angle the light really came from, in radians from
/// the way ahead, and its shift, frequency seen over frequency sent. A dark
/// direction is written as -1 and 0.
#[no_mangle]
pub extern "C" fn sky(n: u32) -> u32 {
    let state = state();
    let Some(settings) = state.read() else { return BAD_SETTINGS };
    let n = n as usize;
    if n < 2 || n > state.buffer.len() / 2 {
        return BAD_REQUEST;
    }
    for i in 0..n {
        let angle = std::f64::consts::PI * i as f64 / (n - 1) as f64;
        let (from, shift) = settings.look(angle).map_or((-1.0, 0.0), |ray| (ray.from, ray.shift));
        state.buffer[2 * i..2 * i + 2].copy_from_slice(&[from, shift]);
    }
    DONE
}

/// What a camera far outside sees of the bubble from `angle` radians off the
/// way ahead (see `Settings::seen`), on an `n` by `n` grid of its picture that
/// reaches `half` bubble radii either side of the centre, row by row from the
/// top left. Writes 4 numbers a point: the direction the light came from (x
/// ahead, y up, z towards the camera's side) and its shift, or 4 zeros where
/// no light arrives. Needs the room `points(2 * n * n)` makes. The bottom half
/// is the top half's mirror, so only the top half is traced.
#[no_mangle]
pub extern "C" fn view(angle: f64, half: f64, n: u32) -> u32 {
    let state = state();
    let Some(settings) = state.read() else { return BAD_SETTINGS };
    let n = n as usize;
    let fits = angle > 0.0 && angle < std::f64::consts::PI && half > 0.0 && half <= 100.0;
    let room = n.checked_mul(n).and_then(|m| m.checked_mul(4));
    if n < 2 || room.is_none_or(|m| m > state.buffer.len()) || !fits {
        return BAD_REQUEST;
    }
    let across = |i: usize| half * (2.0 * i as f64 / (n - 1) as f64 - 1.0);
    for row in 0..n.div_ceil(2) {
        let up = -across(row);
        for col in 0..n {
            let point = settings.seen(angle, across(col), up).map_or([0.0; 4], |s| [s.from[0], s.from[1], s.from[2], s.shift]);
            let top = 4 * (row * n + col);
            let bottom = 4 * ((n - 1 - row) * n + col);
            state.buffer[top..top + 4].copy_from_slice(&point);
            state.buffer[bottom..bottom + 4].copy_from_slice(&[point[0], -point[1], point[2], point[3]]);
        }
    }
    DONE
}
