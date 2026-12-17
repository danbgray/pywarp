use std::fmt;

use crate::{Jet, Wall, WallShape};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    Flat,
    Alcubierre,
}

/// Why some settings were refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Speed,
    Radius,
    Thickness,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Refused::Speed => "speed must be from 0 to 10 times the speed of light",
            Refused::Radius => "radius must be from 10 to 1,000 m",
            Refused::Thickness => "wall thickness must be from 1/1000 to 0.4 of the radius",
        })
    }
}

impl std::error::Error for Refused {}

/// One bubble: a scenario and its assumptions, already checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    scenario: Scenario,
    speed: f64,
    wall: Wall,
}

/// Space at one point: its stretch `B` and the velocity `W` it flows with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Local {
    pub b: Jet,
    pub w: [Jet; 3],
}

impl Settings {
    /// `speed` is in units of the speed of light; lengths are in metres.
    pub fn new(
        scenario: Scenario,
        shape: WallShape,
        speed: f64,
        radius: f64,
        thickness: f64,
    ) -> Result<Self, Refused> {
        if !(0.0..=10.0).contains(&speed) {
            return Err(Refused::Speed);
        }
        if !(10.0..=1000.0).contains(&radius) {
            return Err(Refused::Radius);
        }
        // The slack is for limits worked out in decimal, such as 0.4 * 700.
        if !((1.0 - 1e-9) / 1000.0..=0.4 * (1.0 + 1e-9)).contains(&(thickness / radius)) {
            return Err(Refused::Thickness);
        }
        Ok(Settings { scenario, speed, wall: Wall { shape, radius, thickness } })
    }

    pub fn scenario(&self) -> Scenario {
        self.scenario
    }

    pub fn speed(&self) -> f64 {
        self.speed
    }

    pub fn wall(&self) -> Wall {
        self.wall
    }

    /// Space at the point `p`, with the ship at the origin.
    pub fn local(&self, p: [f64; 3]) -> Local {
        let still = Jet::constant(0.0);
        let b = Jet::constant(1.0);
        match self.scenario {
            Scenario::Flat => Local { b, w: [still; 3] },
            Scenario::Alcubierre => {
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let [f, f1, f2] = self.wall.at(r);
                let along = self.speed * (Jet::radial(p, f, f1, f2) - Jet::constant(1.0));
                Local { b, w: [along, still, still] }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alcubierre(speed: f64, radius: f64, thickness: f64) -> Result<Settings, Refused> {
        Settings::new(Scenario::Alcubierre, WallShape::Tanh, speed, radius, thickness)
    }

    #[test]
    fn bad_settings_are_refused_by_name() {
        for speed in [-0.1, 10.1, f64::NAN, f64::INFINITY] {
            assert_eq!(alcubierre(speed, 100.0, 20.0), Err(Refused::Speed));
        }
        for radius in [0.0, 9.9, 1001.0, f64::NAN, -100.0] {
            assert_eq!(alcubierre(0.5, radius, 20.0), Err(Refused::Radius));
        }
        for thickness in [0.0, 0.09, 40.1, f64::NAN, -1.0] {
            assert_eq!(alcubierre(0.5, 100.0, thickness), Err(Refused::Thickness));
        }
        assert!(Refused::Radius.to_string().contains("1,000 m"));
    }

    #[test]
    fn the_ends_of_each_range_are_allowed() {
        for radius in [10.0, 70.0, 700.0, 1000.0] {
            for thickness in [radius / 1000.0, 0.4 * radius] {
                assert!(alcubierre(0.0, radius, thickness).is_ok());
                assert!(alcubierre(10.0, radius, thickness).is_ok());
            }
        }
    }

    #[test]
    fn space_is_still_at_the_ship_and_rushes_past_outside() {
        let space = alcubierre(2.0, 100.0, 5.0).unwrap();
        assert!(space.local([0.0; 3]).w[0].v.abs() < 1e-12);
        assert!((space.local([0.0, 300.0, 0.0]).w[0].v + 2.0).abs() < 1e-12);
    }
}
