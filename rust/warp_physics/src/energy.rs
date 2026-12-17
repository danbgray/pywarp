use std::f64::consts::PI;

use crate::Local;

impl Local {
    /// How fast the volume of space grows here, per metre of time: the trace
    /// of `K`. Negative means it contracts.
    pub fn stretching(&self) -> f64 {
        let along: f64 = (0..3).map(|i| self.w[i].d[i]).sum();
        along + 3.0 * self.drift() / self.b.v
    }

    /// Energy density for an observer at rest with the flow, in 1 / m^2:
    /// `(3R + theta^2 - K_ij K^ij) / (16 pi)`.
    pub fn energy_density(&self) -> f64 {
        let b = self.b.v;
        let mut squares = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                // K_ij / B^2, so its square is already K_ij K^ij.
                let mut rate = 0.5 * (self.w[j].d[i] + self.w[i].d[j]);
                if i == j {
                    rate += self.drift() / b;
                }
                squares += rate * rate;
            }
        }
        let theta = self.stretching();
        (self.curvature() + theta * theta - squares) / (16.0 * PI)
    }

    /// The curvature of space itself, `3R = -4 lap(B) / B^3 + 2 |grad B|^2 / B^4`.
    fn curvature(&self) -> f64 {
        let b = self.b.v;
        let laplacian: f64 = (0..3).map(|i| self.b.h[i][i]).sum();
        let gradient2: f64 = self.b.d.iter().map(|d| d * d).sum();
        (2.0 * gradient2 / b - 4.0 * laplacian) / b.powi(3)
    }

    /// `W . grad B`
    fn drift(&self) -> f64 {
        (0..3).map(|i| self.w[i].v * self.b.d[i]).sum()
    }
}
