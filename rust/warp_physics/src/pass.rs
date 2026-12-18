use crate::sky::dormand_prince;
use crate::Settings;

/// Light that reached a camera far outside the bubble.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    /// The direction the light came from, as a unit vector: x is the way
    /// ahead, y is up in the camera's picture, and z points to the camera's
    /// side of the line of flight.
    pub from: [f64; 3],
    /// The frequency seen divided by the frequency sent: above 1 is bluer.
    pub shift: f64,
}

/// Past this, light has been squeezed by e^40: it never got out.
const TRAPPED: f64 = 40.0;
const MOST_STEPS: usize = 20_000;
/// Looser than the view from the ship: these rays are for a picture, and there are thousands.
const TOLERANCE: f64 = 1e-8;

impl Settings {
    /// The light a far camera sees at one point of its picture. The camera
    /// is at rest in the space the bubble moves through, `angle` radians from
    /// the way ahead, on the z side. `right` and `up` are in bubble radii from
    /// the centre of the picture: right is the way ahead as the camera sees it.
    /// `None` is a dark point: no light from outside arrives there.
    ///
    /// A point of the picture is where its light would cross if there were no
    /// bubble. The bubble's frame does not change, so `H = |p| + p . W` stays
    /// the same along a ray, and `dp/dt = -p_x grad W_x`: light moving square
    /// to the line of flight has `p_x = 0`, and is never bent.
    pub fn seen(&self, angle: f64, right: f64, up: f64) -> Option<Seen> {
        let radius = self.wall().radius;
        let edge = self.wall().span().1 / radius;
        let (sin, cos) = angle.sin_cos();
        let camera = [cos, 0.0, sin];
        let away = self.local([2.0 * edge * radius, 0.0, 0.0]).w[0].v;
        // light on its way to the camera, in the bubble's frame, before it meets the bubble
        let line = [cos + away, 0.0, sin];
        let point = [right * sin, up, -right * cos];
        let (pl, ll, pp) = (dot(point, line), dot(line, line), dot(point, point));
        let room = pl * pl - ll * (pp - edge * edge);
        if room <= 0.0 {
            return Some(Seen { from: camera.map(|c| -c), shift: 1.0 });
        }
        if ll < 1e-18 {
            return None;
        }
        let t = (-pl + room.sqrt()) / ll;
        // traced back from the camera: the light's place, then its momentum
        let back = |s: [f64; 6]| {
            let w = self.local([s[0] * radius, s[1] * radius, s[2] * radius]).w[0];
            let size = (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]).sqrt();
            let push = s[3] * radius;
            [-(s[3] / size + w.v), -s[4] / size, -s[5] / size, push * w.d[0], push * w.d[1], push * w.d[2]]
        };
        let mut at = [point[0] + t * line[0], point[1], point[2] + t * line[2], camera[0], 0.0, camera[2]];
        let mut step = 0.01;
        for _ in 0..MOST_STEPS {
            let (next, error) = dormand_prince(back, at, step, TOLERANCE);
            if error <= 1.0 {
                at = next;
                let size = (at[3] * at[3] + at[4] * at[4] + at[5] * at[5]).sqrt();
                if size.ln() > TRAPPED {
                    return None;
                }
                let place = [at[0], at[1], at[2]];
                let going = back(at);
                if dot(place, [going[0], going[1], going[2]]) > 0.0 && dot(place, place) >= edge * edge {
                    return Some(Seen {
                        from: [-at[3] / size, -at[4] / size, -at[5] / size],
                        shift: 1.0 / size,
                    });
                }
            }
            step *= (0.9 * error.max(1e-10).powf(-0.2)).clamp(0.2, 4.0);
        }
        None
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
