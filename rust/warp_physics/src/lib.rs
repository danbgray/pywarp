//! Warp drive spacetimes from exact formulas.
//!
//! Everything is in the bubble's own frame, moving along x. Clocks of the
//! resting observers run at the normal rate, space has the metric
//! `B^2 (dx^2 + dy^2 + dz^2)`, and it flows past with velocity `W`.
//! Lengths are in metres and G = c = 1.

mod energy;
mod jet;
mod pass;
mod rings;
mod scenario;
mod sky;
mod total;
mod wall;

pub use jet::Jet;
pub use pass::Seen;
pub use scenario::{Local, Refused, Scenario, Settings};
pub use sky::Ray;
pub use total::{Total, KG_PER_METRE, SOLAR_MASS_METRES};
pub use wall::{Wall, WallShape};
