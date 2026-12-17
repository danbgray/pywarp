use crate::Settings;

impl Settings {
    /// `n` distances from 0 to `outer`, always growing, with at least half of the
    /// steps inside the wall. A picture drawn on them shows the wall's real
    /// height however thin it is. `None` if `n` is under 8 or `outer` is not a
    /// length.
    pub fn rings(&self, n: usize, outer: f64) -> Option<Vec<f64>> {
        if n < 8 || !outer.is_finite() || outer <= 0.0 {
            return None;
        }
        let wall = self.wall();
        let (from, to) = wall.span();
        // Past 2.5 thicknesses a tanh wall has under 1/5000 of its slope left.
        let near = |r: f64| r.clamp(0.0, outer);
        let low = near(from.max(wall.radius - 2.5 * wall.thickness));
        let high = near(to.min(wall.radius + 2.5 * wall.thickness));

        let steps = n - 1;
        let even = |length: f64| (length / outer * steps as f64).round() as usize;
        let wanted = if high > low { even(high - low).max(steps.div_ceil(2)) } else { 0 };
        let sides = usize::from(low > 0.0) + usize::from(high < outer);
        let packed = wanted.min(steps - sides);
        let rest = steps - packed;
        let inside = if low <= 0.0 {
            0
        } else if high >= outer {
            rest
        } else {
            let share = low / (low + outer - high) * rest as f64;
            (share.round() as usize).clamp(1, rest - 1)
        };

        let mut rings = vec![0.0];
        for (count, start, end) in
            [(inside, 0.0, low), (packed, low, high), (rest - inside, high, outer)]
        {
            for i in 1..=count {
                let along = i as f64 / count as f64;
                rings.push(if i == count { end } else { start + along * (end - start) });
            }
        }
        Some(rings)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Scenario, Settings, WallShape};

    #[test]
    fn rings_cover_the_picture_and_pack_into_the_wall() {
        for shape in [WallShape::Tanh, WallShape::Compact] {
            for thickness in [0.1, 1.0, 20.0, 40.0] {
                let space =
                    Settings::new(Scenario::Alcubierre, shape, 1.0, 100.0, thickness).unwrap();
                for (n, outer) in [(60, 200.0), (120, 250.0), (8, 100.0), (61, 100.01), (60, 50.0)] {
                    let rings = space.rings(n, outer).unwrap();
                    assert_eq!(rings.len(), n, "{shape:?} {thickness} {outer}");
                    assert_eq!((rings[0], rings[n - 1]), (0.0, outer));
                    assert!(rings.windows(2).all(|pair| pair[0] < pair[1]));
                    if outer >= 200.0 {
                        let close = rings.iter().filter(|r| (*r - 100.0).abs() <= thickness);
                        assert!(close.count() >= 8, "{shape:?} {thickness} {outer}");
                    }
                }
                assert_eq!(space.rings(7, 200.0), None);
                assert_eq!(space.rings(60, f64::NAN), None);
                assert_eq!(space.rings(60, 0.0), None);
            }
        }
    }
}
