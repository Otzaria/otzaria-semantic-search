//! Optional build-side encoding strategies. Decoding remains the existing codec's.
//!
//! The strategy is recorded in the release manifest and replayed by G8. Absence keeps
//! the historical encoder byte for byte. No model, query vector or wire-format changes.

use crate::semantic::oxv::codec::{Codec, Encoded, CODEC_I8_SYM_VEC};
use crate::semantic::versioning::IndexVersion;
use serde::{Deserialize, Serialize};

pub const ROT_HEAD_SOURCE_NORM_V1: &str = "rot-head-source-norm-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "algorithm", deny_unknown_fields)]
pub enum VectorEncoding {
    #[serde(rename = "i8-norm-v1")]
    I8NormV1 {},
    #[serde(rename = "i8-angular-norm-v1")]
    I8AngularNormV1 {},
    #[serde(rename = "rot-head-source-norm-v1")]
    RotHeadSourceNormV1 {},
}

impl VectorEncoding {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "i8-angular-norm-v1" => Ok(Self::I8AngularNormV1 {}),
            "i8-norm-v1" => Ok(Self::I8NormV1 {}),
            ROT_HEAD_SOURCE_NORM_V1 => Ok(Self::RotHeadSourceNormV1 {}),
            _ => Err(format!("unknown vector encoding {name:?}")),
        }
    }

    pub fn validate_codec(self, codec: &Codec) -> Result<(), String> {
        let valid = match self {
            Self::RotHeadSourceNormV1 {} => codec.rotated().is_some(),
            _ => codec.id() == CODEC_I8_SYM_VEC,
        };
        if valid {
            Ok(())
        } else {
            Err(match self {
                Self::RotHeadSourceNormV1 {} => {
                    "rot-head-source-norm-v1 requires rot192-i8i4".to_string()
                }
                _ => "vector encoding strategies require i8-sym-vec".to_string(),
            })
        }
    }

    /// Replay a strategy without changing the decoder, codec params, or tail bytes.
    pub fn encode_with_codec(
        self,
        codec: &Codec,
        vector: &[f32],
        out: &mut [u8],
    ) -> Result<Encoded, String> {
        self.validate_codec(codec)?;
        if vector.len() != codec.dim() || out.len() != codec.bytes_per_vector() {
            return Err("vector encoding has the wrong vector/code width".to_string());
        }
        if vector.iter().any(|x| !x.is_finite()) {
            return Err("vector encoding requires finite source components".to_string());
        }
        if self != (Self::RotHeadSourceNormV1 {}) {
            return Ok(Encoded {
                clipped: 0,
                scale: Some(self.encode(vector, out)),
            });
        }
        let mut encoded = codec.encode(vector, out);
        let rotated = codec.rotated().expect("validated rotated codec");
        // Match the frozen Python prototype: rotate in f64, round each result to f32,
        // then accumulate those f32 source energies in f64. Codec::encode's bytes stay
        // untouched. The ordinary native decoder defines head and tail energy.
        let width = rotated.head + rotated.tail;
        let mut stack = [0f64; 256];
        let mut heap = Vec::new();
        let y = if width <= stack.len() {
            &mut stack[..width]
        } else {
            heap.resize(width, 0.0);
            &mut heap
        };
        crate::semantic::oxv::rotation::rotate(&rotated.rotation, vector, y);
        let source_squared: f64 = y.iter().map(|x| f64::from(*x as f32).powi(2)).sum();
        let scale = encoded.scale.expect("rotated codec has vector scale");
        let head_squared: f64 = out[..rotated.head]
            .iter()
            .zip(rotated.scale.iter())
            .map(|(code, spread)| f64::from(f32::from(*code as i8) * scale * spread).powi(2))
            .sum();
        let mut tail_squared = 0.0f64;
        for (j, byte) in out[rotated.head..].iter().enumerate() {
            for (half, code) in [byte & 15, byte >> 4].into_iter().enumerate() {
                let d = 2 * j + half;
                let value = rotated.lo[d] + f32::from(code) * rotated.step(d);
                tail_squared += f64::from(value).powi(2);
            }
        }
        let remaining = source_squared - tail_squared;
        if !(remaining.is_finite()
            && remaining > 0.0
            && head_squared.is_finite()
            && head_squared > 0.0)
        {
            return Err(
                "infeasible source-norm correction: tail leaves no positive head energy"
                    .to_string(),
            );
        }
        let corrected = scale * ((remaining / head_squared).sqrt() as f32);
        if !(corrected.is_finite() && corrected > 0.0) {
            return Err("source-norm correction produced no finite positive scale".to_string());
        }
        encoded.scale = Some(corrected);
        Ok(encoded)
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
        let steps = match self {
            Self::I8NormV1 {} => 0,
            Self::I8AngularNormV1 {} => 8,
            Self::RotHeadSourceNormV1 {} => panic!("rotated encoding requires encode_with_codec"),
        };
        for step in 0..=steps {
            let grid = base * (1.0 + step as f32 * 0.001);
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
        (norm_squared / best_norm).sqrt() as f32
    }
}

/// The explicit store policy and the selected encoder must agree before writing or G8.
pub fn validate_identity(
    identity: &IndexVersion,
    encoding: Option<VectorEncoding>,
) -> Result<(), String> {
    let expected = match encoding {
        Some(VectorEncoding::RotHeadSourceNormV1 {}) => Some(ROT_HEAD_SOURCE_NORM_V1),
        _ => None,
    };
    if identity.store.vector_normalization.as_deref() != expected {
        return Err(format!("store.vector_normalization {:?} does not match vector encoding {:?}; start a new policy-bound base", identity.store.vector_normalization, encoding));
    }
    Ok(())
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
        for bad in [
            r#"{"algorithm":"future"}"#,
            r#"{"algorithm":"i8-angular-norm-v1","steps":8}"#,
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
}

#[cfg(test)]
mod rotated_policy_tests {
    use super::*;
    use crate::distribution::package::PackageKind;
    use crate::semantic::oxv::testing::{key, spec, TempDir};
    use crate::semantic::oxv::writer::SegmentBuilder;

    fn identity_rotation_codec(lo: Vec<f32>, hi: Vec<f32>) -> Codec {
        Codec::rot_i8i4(
            4,
            2,
            2,
            vec![0.5, 1.25],
            lo,
            hi,
            vec![
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
        )
        .unwrap()
    }

    #[test]
    fn source_norm_changes_only_scale_keeps_codes_params_and_true_clipping() {
        let codec = identity_rotation_codec(vec![-1., -1.], vec![1., 1.]);
        let params = codec.params().to_vec();
        for x in [[0.62, -0.73, 0.12, 0.18], [0.8, 0.9, 3.0, 0.2]] {
            let mut old = vec![0; codec.bytes_per_vector()];
            let mut codes = old.clone();
            let legacy = codec.encode(&x, &mut old);
            let encoded = VectorEncoding::RotHeadSourceNormV1 {}
                .encode_with_codec(&codec, &x, &mut codes)
                .unwrap();
            assert_eq!(codes, old);
            assert_eq!(encoded.clipped, legacy.clipped);
            assert_eq!(codec.params(), params);
            let mut decoded = vec![0.; 4];
            codec.decode(&codes, encoded.scale, &mut decoded);
            let energy = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
            assert!((energy(&decoded) / energy(&x) - 1.).abs() < 3e-7);
        }
        let dir = TempDir::new("rot_policy_counted_clips");
        let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 1), codec.clone());
        builder.add_book("book", &[(key(1), 0)], &[], &[]).unwrap();
        let mut sink = builder.write(&dir.join("segment.oxv")).unwrap();
        let mut codes = vec![0; codec.bytes_per_vector()];
        let encoded = VectorEncoding::RotHeadSourceNormV1 {}
            .encode_with_codec(&codec, &[0.8, 0.9, 3., 0.2], &mut codes)
            .unwrap();
        assert_eq!(encoded.clipped, 1);
        assert!(sink.push_encoded_counted(&codes, encoded.scale, 3).is_err());
        assert!(sink
            .push_encoded_counted(&codes[..1], encoded.scale, 1)
            .is_err());
        sink.push_encoded_counted(&codes, encoded.scale, encoded.clipped)
            .unwrap();
        // A rejected extra write must not increment the true count.
        assert!(sink.push_encoded_counted(&codes, encoded.scale, 1).is_err());
        assert_eq!(sink.finish().unwrap().clipped_components, 1);
    }

    #[test]
    fn infeasible_or_nonfinite_source_norm_is_refused_without_a_fallback() {
        let bad = identity_rotation_codec(vec![1., 1.], vec![2., 2.]);
        let mut codes = vec![0; bad.bytes_per_vector()];
        let policy = VectorEncoding::RotHeadSourceNormV1 {};
        assert!(policy
            .encode_with_codec(&bad, &[0.1, 0.1, 0., 0.], &mut codes)
            .unwrap_err()
            .contains("infeasible"));
        assert!(policy
            .encode_with_codec(&bad, &[0.; 4], &mut codes)
            .is_err());
        assert!(policy
            .encode_with_codec(&bad, &[f32::NAN, 0., 0., 0.], &mut codes)
            .is_err());
        assert!(policy
            .validate_codec(&Codec::i8_sym_vec(4).unwrap())
            .is_err());
        assert!(VectorEncoding::I8NormV1 {}.validate_codec(&bad).is_err());
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn frozen_daas_python_frames_preserve_codes_and_source_norm() {
        let codec = Codec::from_params(
            crate::semantic::oxv::codec::CODEC_ROT_I8I4,
            256,
            include_bytes!("../../tests/data/daas_codec/codec_params.bin"),
        )
        .unwrap();
        let input = floats(include_bytes!(
            "../../tests/data/daas_codec/original_documents.bin"
        ));
        let codes = include_bytes!("../../tests/data/daas_codec/codes.bin");
        let scales = floats(include_bytes!("../../tests/data/daas_codec/scales.bin"));
        let expected = floats(include_bytes!(
            "../../tests/data/daas_codec/expected_decoded.bin"
        ));
        let mut encoded = vec![0; codec.bytes_per_vector()];
        let mut decoded = vec![0.; 256];
        for (i, x) in input.chunks_exact(256).enumerate() {
            let e = VectorEncoding::RotHeadSourceNormV1 {}
                .encode_with_codec(&codec, x, &mut encoded)
                .unwrap();
            assert_eq!(encoded, &codes[i * 192..(i + 1) * 192]);
            assert!((e.scale.unwrap() / scales[i] - 1.).abs() < 3e-7);
            codec.decode(&encoded, e.scale, &mut decoded);
            assert!(decoded
                .iter()
                .zip(&expected[i * 256..(i + 1) * 256])
                .all(|(a, b)| (a - b).abs() < 2e-7));
        }
    }

    /// Optional complete, read-only replay of the retained 12,757-document audit frames.
    #[test]
    #[ignore = "requires DAAS_NATIVE_FIXTURE_DIR with frozen research frames"]
    fn all_retained_daas_native_frames() {
        let root = std::path::PathBuf::from(std::env::var_os("DAAS_NATIVE_FIXTURE_DIR").unwrap());
        let codec = Codec::from_params(
            crate::semantic::oxv::codec::CODEC_ROT_I8I4,
            256,
            &std::fs::read(root.join("codec_params.bin")).unwrap(),
        )
        .unwrap();
        for (set, want_clips) in [("old_dev", 35), ("new_dev", 20)] {
            let input =
                floats(&std::fs::read(root.join(set).join("original_documents.bin")).unwrap());
            let codes = std::fs::read(root.join(set).join("codes.bin")).unwrap();
            let scales = floats(&std::fs::read(root.join(set).join("scales.bin")).unwrap());
            let expected =
                floats(&std::fs::read(root.join(set).join("expected_decoded.bin")).unwrap());
            let mut encoded = vec![0; codec.bytes_per_vector()];
            let mut decoded = vec![0.; 256];
            let mut clips = 0;
            let mut max_relative_scale = 0.0f32;
            for (i, x) in input.chunks_exact(256).enumerate() {
                let e = VectorEncoding::RotHeadSourceNormV1 {}
                    .encode_with_codec(&codec, x, &mut encoded)
                    .unwrap();
                clips += e.clipped;
                assert_eq!(encoded, &codes[i * 192..(i + 1) * 192]);
                max_relative_scale =
                    max_relative_scale.max((e.scale.unwrap() / scales[i] - 1.).abs());
                codec.decode(&encoded, e.scale, &mut decoded);
                assert!(
                    decoded
                        .iter()
                        .zip(&expected[i * 256..(i + 1) * 256])
                        .all(|(a, b)| (a - b).abs() < 2e-7),
                    "{set}/{i}"
                );
            }
            assert!(max_relative_scale < 3e-7, "{set}: {max_relative_scale}");
            assert_eq!(clips, want_clips);
            eprintln!(
                "{set}: {} documents, {clips} clips, max relative scale delta {max_relative_scale}",
                input.len() / 256
            );
        }
    }
}
