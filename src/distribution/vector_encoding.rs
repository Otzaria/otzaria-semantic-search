//! Optional build-side encoding strategies. Decoding remains the existing codec's.
//!
//! The strategy is recorded in the release manifest and replayed by G8. Absence keeps
//! the historical encoder byte for byte. No model, query vector or wire-format changes.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "algorithm", deny_unknown_fields)]
pub enum VectorEncoding {
    #[serde(rename = "i8-norm-v1")]
    I8NormV1 {},
    #[serde(rename = "i8-angular-norm-v1")]
    I8AngularNormV1 {},
    #[serde(rename = "i8-angular-refine-v1")]
    I8AngularRefineV1 {},
}

impl VectorEncoding {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "i8-angular-norm-v1" => Ok(Self::I8AngularNormV1 {}),
            "i8-norm-v1" => Ok(Self::I8NormV1 {}),
            "i8-angular-refine-v1" => Ok(Self::I8AngularRefineV1 {}),
            _ => Err(format!("unknown vector encoding {name:?}")),
        }
    }

    /// Keep the source norm and choose the least angular error among nine unclipped
    /// i8 grids. Grid zero is the historical grid; ties retain the earlier grid.
    /// All selection uses only this vector, never a query or relevance label.
    pub fn encode(self, vector: &[f32], out: &mut [u8]) -> f32 {
        assert_eq!(vector.len(), out.len());
        let max = vector.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let base = max / 127.0;
        if base <= 0.0 {
            out.fill(0);
            return 0.0;
        }
        let norm_squared: f64 = vector.iter().map(|x| f64::from(*x).powi(2)).sum();
        let (mut best_grid, mut best_dot, mut best_norm) = (base, 0.0f64, 1.0f64);
        let (last_step, step_size) = match self {
            Self::I8NormV1 {} => (0, 0.001),
            Self::I8AngularNormV1 {} => (8, 0.001),
            Self::I8AngularRefineV1 {} => (32, 0.0005),
        };
        for step in 0..=last_step {
            let grid = base * (1.0 + step as f32 * step_size);
            let (mut dot, mut norm) = (0.0f64, 0.0f64);
            for value in vector {
                let code = f64::from((*value / grid).round().clamp(-127.0, 127.0));
                dot += f64::from(*value) * code;
                norm += code * code;
            }
            if norm > 0.0 && dot * dot * best_norm > best_dot * best_dot * norm {
                best_grid = grid;
                best_dot = dot;
                best_norm = norm;
            }
        }
        for (byte, value) in out.iter_mut().zip(vector) {
            *byte = ((*value / best_grid).round().clamp(-127.0, 127.0) as i8) as u8;
        }
        if matches!(self, Self::I8AngularRefineV1 {}) {
            // With all other integer coordinates fixed, the maximum of
            // (d + x*k)/sqrt(n + k*k) is at k=x*n/d. Check its two integer
            // neighbours, bounded to the existing codec's [-127,127]. Every
            // accepted update strictly improves cosine; ties keep old bytes.
            // Two deterministic sweeps use the source vector only.
            for _ in 0..2 {
                let mut changed = false;
                for (byte, value) in out.iter_mut().zip(vector) {
                    let x = f64::from(*value);
                    let old = f64::from(*byte as i8);
                    let without_dot = best_dot - x * old;
                    let without_norm = best_norm - old * old;
                    if without_dot <= 0.0 || without_norm <= 0.0 {
                        continue;
                    }
                    let optimum = (x * without_norm / without_dot).clamp(-127.0, 127.0);
                    let (mut code, mut dot, mut norm) = (old, best_dot, best_norm);
                    for candidate in [optimum.floor(), optimum.ceil()] {
                        let d = without_dot + x * candidate;
                        let n = without_norm + candidate * candidate;
                        if d > 0.0 && n > 0.0 && d * d * norm > dot * dot * n {
                            (code, dot, norm) = (candidate, d, n);
                        }
                    }
                    if code != old {
                        *byte = (code as i8) as u8;
                        (best_dot, best_norm) = (dot, norm);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        (norm_squared / best_norm).sqrt() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic::oxv::codec::Codec;

    #[test]
    fn strategy_is_explicit_versioned_and_refuses_unknown_settings() {
        assert_eq!(
            serde_json::to_value(VectorEncoding::I8AngularNormV1 {}).unwrap(),
            serde_json::json!({"algorithm":"i8-angular-norm-v1"})
        );
        assert_eq!(
            serde_json::to_value(VectorEncoding::parse("i8-angular-refine-v1").unwrap()).unwrap(),
            serde_json::json!({"algorithm":"i8-angular-refine-v1"})
        );
        for bad in [
            r#"{"algorithm":"future"}"#,
            r#"{"algorithm":"i8-angular-norm-v1","steps":8}"#,
            r#"{"algorithm":"i8-angular-refine-v1","steps":32}"#,
        ] {
            assert!(serde_json::from_str::<VectorEncoding>(bad).is_err());
        }
        assert!(VectorEncoding::parse("future").is_err());
    }

    #[test]
    fn keeps_norm_and_never_worsens_direction_against_the_legacy_grid() {
        let codec = Codec::i8_sym_vec(768).unwrap();
        for seed in 1..=32 {
            let x: Vec<f32> = (0..768)
                .map(|d| (((d * 73 + seed * 13) as f32).sin() * ((d + 7) as f32).cos()) / 20.0)
                .collect();
            let mut old = vec![0; 768];
            let mut new = vec![0; 768];
            let old_scale = codec.encode(&x, &mut old).scale.unwrap();
            let scale = VectorEncoding::I8AngularNormV1 {}.encode(&x, &mut new);
            let stats = |codes: &[u8], s: f32| {
                let (mut dot, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64);
                for (a, b) in x.iter().zip(codes) {
                    let a = f64::from(*a);
                    let b = f64::from(*b as i8) * f64::from(s);
                    dot += a * b;
                    xx += a * a;
                    yy += b * b;
                }
                (dot / (xx * yy).sqrt(), (yy / xx).sqrt())
            };
            let before = stats(&old, old_scale);
            let after = stats(&new, scale);
            assert!(after.0 + 1e-12 >= before.0);
            assert!((after.1 - 1.0).abs() < 1e-7);
            assert!(scale.is_finite() && scale > 0.0);
            let mut again = vec![0; 768];
            assert_eq!(
                VectorEncoding::I8AngularNormV1 {}.encode(&x, &mut again),
                scale
            );
            assert_eq!(new, again);
        }
    }

    #[test]
    fn refinement_improves_source_angles_and_preserves_norm_without_query_inputs() {
        let mut improved = 0;
        for seed in 1..=48 {
            let x: Vec<f32> = (0..768)
                .map(|d| ((d * 73 + seed * 13) as f32).sin() * 0.03)
                .collect();
            let mut before = vec![0; x.len()];
            let mut after = vec![0; x.len()];
            VectorEncoding::I8AngularNormV1 {}.encode(&x, &mut before);
            let scale = VectorEncoding::I8AngularRefineV1 {}.encode(&x, &mut after);
            let cosine = |codes: &[u8]| {
                let (mut d, mut n, mut xx) = (0.0f64, 0.0f64, 0.0f64);
                for (a, b) in x.iter().zip(codes) {
                    let a = f64::from(*a);
                    let b = f64::from(*b as i8);
                    d += a * b;
                    n += b * b;
                    xx += a * a;
                }
                (d / (n * xx).sqrt(), n, xx)
            };
            let old = cosine(&before);
            let new = cosine(&after);
            assert!(new.0 + 1e-12 >= old.0);
            improved += usize::from(new.0 > old.0 + 1e-10);
            assert!((f64::from(scale).powi(2) * new.1 / new.2 - 1.0).abs() < 2e-7);
            let mut repeated = vec![0; x.len()];
            assert_eq!(
                VectorEncoding::I8AngularRefineV1 {}.encode(&x, &mut repeated),
                scale
            );
            assert_eq!(after, repeated);
        }
        assert!(improved >= 24, "only {improved} vectors improved");
        let mut zero = [1; 768];
        assert_eq!(
            VectorEncoding::I8AngularRefineV1 {}.encode(&[0.0; 768], &mut zero),
            0.0
        );
        assert_eq!(zero, [0; 768]);
    }
}
