//! The gates a release passes before it is published (spec §5.6).
//!
//! [`verify_release`] — `assemble --verify` — checks the ones the build's own inputs
//! decide: **G1** identity and codec, **G5** fidelity, **G7** size, **G8** determinism,
//! **G9** the package — and reports **G10**, growth, as a number. The others need the
//! release index and belong to the plugin's validator, which takes from here what it
//! needs:
//!
//! * [`simulate_device`] — the set a device holds after installing the previous published
//!   state and the new release, opened with the runtime reader (G3, G4, G6);
//! * [`coverage`] — every record of a plan reachable in that set (G3);
//! * [`book_records`] — a book's records in the set, with their hints, to resolve (G4);
//! * [`ExactReference`] and [`recall`] — the exact `f32` scan of the same keys a retrieval
//!   check compares the set's scan with (G6).

use crate::cancellation::CancellationToken;
use crate::distribution::assemble::{
    assemble, check_warehouse, AssembleRequest, EpochChoice, RELEASE_FILE, SEGMENT_FILE,
};
use crate::distribution::files::{hex, malformed, read_json, sha256, FileDigest};
use crate::distribution::ledger::{manifest_file_name, Ledger};
use crate::distribution::package::{ArtifactExpectation, IndexPackage, PackageKind};
use crate::distribution::plan::Plan;
use crate::distribution::warehouse::Warehouse;
use crate::errors::{ArtifactError, PackError, SemanticSearchError};
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::oxv::codec::{Codec, CodecSpec};
use crate::semantic::oxv::occurrence::ALIAS_WINDOW;
use crate::semantic::oxv::reader::Segment;
use crate::semantic::segment_set::{
    install_package, InstallExpectation, InstallSource, ReleaseManifest, SegmentSet,
};
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::{Path, PathBuf};

/// G1: the most of a segment's components `i8-sym-dim` may clip.
pub const G1_MAX_CLIP_RATE: f64 = 1e-4;
/// G5: vectors compared with their `f32` originals.
pub const G5_SAMPLES: usize = 20_000;
/// G5: the least mean cosine of a decoded vector and its original.
pub const G5_MIN_MEAN_COSINE: f64 = 0.9995;
/// G5: the least 0.1st-percentile cosine.
pub const G5_MIN_P001_COSINE: f64 = 0.998;
/// G5 for `rot192-i8i4`, which drops the components past its 192 and so cannot reach the
/// int8 floors: the least mean cosine, and the least 0.1st percentile. On v31 it measures
/// 0.9975 and 0.9938.
pub const G5_ROT_MIN_MEAN_COSINE: f64 = 0.997;
pub const G5_ROT_MIN_P001_COSINE: f64 = 0.99;
/// G6 for `rot192-i8i4`, checked by the validator: the least recall@10 and recall@50 of the
/// set's scan against the exact `f32` one ([`ExactReference`]).
pub const G6_ROT_MIN_RECALL_AT_10: f64 = 0.98;
pub const G6_ROT_MIN_RECALL_AT_50: f64 = 0.98;
/// G7: the largest base, in bytes.
// Full native-width libraries can exceed 4 GB without exceeding the OXV u64
// layout. This is a distribution budget, not a target-device RAM/latency claim.
pub const G7_MAX_BASE_BYTES: u64 = 16_000_000_000;
/// G7: the largest delta, as a fraction of its base; a larger one is published as a base.
pub const G7_MAX_DELTA_RATIO: f64 = 0.15;
/// G10: the most a base and its deltas should be, as a multiple of the base; past it the
/// next release should be a base. Reported, not enforced.
pub const G10_MAX_GROWTH: f64 = 1.3;

/// One gate's verdict; its JSON adds `passed`, derived from `status`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    pub gate: &'static str,
    pub status: GateStatus,
    pub detail: String,
}

impl Gate {
    /// False exactly when `status` is `Failed`.
    pub fn passed(&self) -> bool {
        self.status != GateStatus::Failed
    }
}

impl Serialize for Gate {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut gate = serializer.serialize_struct("Gate", 4)?;
        gate.serialize_field("gate", self.gate)?;
        gate.serialize_field("passed", &self.passed())?;
        gate.serialize_field("status", &self.status)?;
        gate.serialize_field("detail", &self.detail)?;
        gate.end()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum GateStatus {
    Passed,
    /// Also a gate that could not check what it should have.
    Failed,
    /// Nothing to check, as `detail` says; not a failure.
    NotApplicable,
}

/// Every gate [`verify_release`] checks, in order.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GateReport {
    pub segment_id: String,
    pub gates: Vec<Gate>,
}

impl GateReport {
    pub fn passed(&self) -> bool {
        self.gates.iter().all(Gate::passed)
    }
}

/// What [`verify_release`] checks a release against: what it was assembled from.
pub struct VerifyRequest<'a> {
    /// The assembled release: its package and `release.json`.
    pub release_dir: &'a Path,
    pub plan: &'a Plan,
    pub warehouse: &'a Warehouse,
    /// The ledger it was assembled against: a delta's, or a base's that kept the epoch.
    pub previous: Option<&'a Ledger>,
    /// Where G8 assembles the release again; removed after.
    pub scratch_dir: PathBuf,
    /// G5's sample; [`G5_SAMPLES`] for a release.
    pub samples: usize,
}

/// Check G1, G5, G7, G8 and G9, and report G10. An `Err` is a release that could not be checked at
/// all, as against a warehouse that fails [`Warehouse::verify`]; a gate that fails is in the report.
pub fn verify_release(request: &VerifyRequest<'_>) -> Result<GateReport, PackError> {
    let dir = request.release_dir;
    check_warehouse(request.plan, request.warehouse)?;
    request.warehouse.verify()?;
    let manifest: ReleaseManifest = read_json(&dir.join(RELEASE_FILE))?;
    if manifest.provenance.passage_package != request.warehouse.identity().passage_package {
        return Err(malformed(
            "the warehouse's passage package does not match the release's provenance",
        ));
    }
    let segment = Segment::open(&dir.join(SEGMENT_FILE))?;
    // The threshold the release's own ledger records its aliases at.
    let alias_threshold = Ledger::open(dir, Some(manifest.to_library_version))
        .ok()
        .and_then(|ledger| ledger.manifest.alias_threshold);
    let encoding: Option<crate::distribution::vector_encoding::VectorEncoding> = manifest
        .vector_encoding
        .clone()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| malformed(format!("invalid vector encoding: {error}")))?;
    if encoding.is_some() && segment.codec().id() != crate::semantic::oxv::codec::CODEC_I8_SYM_VEC {
        return Err(malformed("vector encoding strategies require i8-sym-vec"));
    }
    let content = content_pass(
        &segment,
        request.warehouse,
        request.samples,
        alias_threshold,
        encoding,
    );
    let gates = vec![
        g1(&manifest, &segment, &content),
        g5(&content, manifest.kind, segment.codec()),
        g7(&manifest, request.previous),
        g8(request, &manifest)?,
        g9(dir, &manifest),
        g10(&manifest, request.previous),
    ];
    Ok(GateReport {
        segment_id: manifest.segment_id,
        gates,
    })
}

/// What one pass over every slot found: each slot's codes against its warehouse vector's
/// encoding, the clipped components, and the cosines of the sample.
struct Content {
    slots: u64,
    tombstones: u64,
    foreign: u64,
    without_vector: u64,
    mismatched: u64,
    bad_scales: u64,
    clipped: u64,
    cosines: Vec<f64>,
    /// Alias occurrences, those whose vectors are missing or under the threshold, and the
    /// least cosine of a short line's vector with the one it shares.
    aliases: u64,
    alias_faults: u64,
    alias_min: Option<f64>,
}

fn content_pass(
    segment: &Segment,
    warehouse: &Warehouse,
    samples: usize,
    alias_threshold: Option<f32>,
    encoding: Option<crate::distribution::vector_encoding::VectorEncoding>,
) -> Content {
    let codec = segment.codec();
    let dim = codec.dim();
    let slots = segment.slot_count();
    let step = (slots as usize).div_ceil(samples.max(1)).max(1);
    let (mut original, mut decoded) = (vec![0f32; dim], vec![0f32; dim]);
    let mut encoded = vec![0u8; codec.bytes_per_vector()];
    let counts = segment.counts();
    let mut content = Content {
        slots: u64::from(slots),
        tombstones: counts.tombstones,
        foreign: counts.foreign,
        without_vector: 0,
        mismatched: 0,
        bad_scales: 0,
        clipped: 0,
        cosines: Vec::new(),
        aliases: 0,
        alias_faults: 0,
        alias_min: None,
    };
    for slot in 0..slots {
        let scale = segment.vector_scale(slot);
        if scale.is_some_and(|scale| !(scale.is_finite() && scale > 0.0)) {
            content.bad_scales += 1;
        }
        let key = segment.key(slot);
        let Some(record) = warehouse.find_key_prefix(&key.0[..segment.key_len()]) else {
            content.without_vector += 1;
            continue;
        };
        warehouse.vector(record, &mut original);
        let again = match encoding {
            Some(encoding) => crate::semantic::oxv::codec::Encoded {
                clipped: 0,
                scale: Some(encoding.encode(&original, &mut encoded)),
            },
            None => codec.encode(&original, &mut encoded),
        };
        content.clipped += again.clipped as u64;
        if encoded != segment.vector(slot)
            || again.scale.map(f32::to_bits) != scale.map(f32::to_bits)
        {
            content.mismatched += 1;
        }
        if (slot as usize).is_multiple_of(step) {
            codec.decode(segment.vector(slot), scale, &mut decoded);
            content.cosines.push(cosine(&original, &decoded));
        }
    }
    let width = segment.key_len();
    for row in segment.occurrences().filter(|row| row.is_alias()) {
        content.aliases += 1;
        let pair = warehouse
            .find_key_prefix(&row.anchor.0[..width])
            .zip(warehouse.find_key_prefix(&row.key.0[..width]));
        let Some((own, shared)) = pair else {
            content.alias_faults += 1;
            continue;
        };
        warehouse.vector(own, &mut original);
        warehouse.vector(shared, &mut decoded);
        let value = cosine(&original, &decoded);
        content.alias_min = Some(content.alias_min.map_or(value, |least| least.min(value)));
        if alias_threshold.is_none_or(|threshold| value < f64::from(threshold)) {
            content.alias_faults += 1;
        }
    }
    content
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return 0.0;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

fn gate(gate: &'static str, passed: bool, detail: String) -> Gate {
    Gate {
        gate,
        status: if passed {
            GateStatus::Passed
        } else {
            GateStatus::Failed
        },
        detail,
    }
}

fn not_applicable(gate: &'static str, detail: String) -> Gate {
    Gate {
        gate,
        status: GateStatus::NotApplicable,
        detail,
    }
}

/// G1: the identity is complete and the segment's own; every scale is finite and
/// positive; `i8-sym-dim` clips at most [`G1_MAX_CLIP_RATE`] of the components, and
/// `rot192-i8i4` as much of its tail's.
fn g1(manifest: &ReleaseManifest, segment: &Segment, content: &Content) -> Gate {
    let codec = segment.codec();
    let mut faults = Vec::new();
    if let Err(error) = manifest.identity.validate_complete() {
        faults.push(format!("the identity is incomplete: {error}"));
    }
    if manifest.identity.identity_digest() != segment.identity_digest()
        || manifest.identity_digest != manifest.identity.identity_digest_hex()
    {
        faults.push("the identity digest is not the segment's".to_string());
    }
    if manifest.identity.store.vector_precision != codec.name()
        || manifest.codec_params_sha256 != hex(&segment.codec_params_sha256())
    {
        faults.push("the codec is not the one the manifest declares".to_string());
    }
    let dim_scales = codec.scales().unwrap_or_default();
    let bad = content.bad_scales
        + dim_scales
            .iter()
            .filter(|scale| !(scale.is_finite() && **scale > 0.0))
            .count() as u64;
    if bad > 0 {
        faults.push(format!("{bad} scale(s) are not finite and positive"));
    }
    let components = content.slots * codec.clippable_components() as u64;
    let clip = if codec.name() == "i8-sym-vec"
        && manifest
            .vector_encoding
            .as_ref()
            .and_then(|v| v.get("algorithm"))
            .and_then(|v| v.as_str())
            == Some("i8-angular-refine-v1")
    {
        "bounded source-only integer refinement, checked by G5".to_string()
    } else if !codec.can_clip() {
        "no clipping in this codec".to_string()
    } else if components == 0 {
        "no component to clip: the segment ships no vector".to_string()
    } else {
        let clip_rate = content.clipped as f64 / components as f64;
        if clip_rate > G1_MAX_CLIP_RATE {
            faults.push(format!(
                "{clip_rate:.2e} of the components are clipped, more than {G1_MAX_CLIP_RATE:e}"
            ));
        }
        format!("clip rate {clip_rate:.2e}")
    };
    gate(
        "G1",
        faults.is_empty(),
        if faults.is_empty() {
            format!("identity complete; {} scales sound; {clip}", codec.name())
        } else {
            faults.join("; ")
        },
    )
}

/// G5's floors for `codec`: `(mean, p0.1)`.
pub fn g5_floors(codec: &Codec) -> (f64, f64) {
    if codec.rotated().is_some() {
        (G5_ROT_MIN_MEAN_COSINE, G5_ROT_MIN_P001_COSINE)
    } else {
        (G5_MIN_MEAN_COSINE, G5_MIN_P001_COSINE)
    }
}

/// G5: every slot holds its key's warehouse vector, encoded; on the sample, the decoded
/// vectors' cosine with their originals has a mean and a 0.1st percentile of at least the
/// codec's [floors](g5_floors). Not applicable to a delta with no slot; any other empty or
/// non-finite sample fails.
fn g5(content: &Content, kind: PackageKind, codec: &Codec) -> Gate {
    let (min_mean, min_p001) = g5_floors(codec);
    if content.slots == 0 {
        return match kind {
            PackageKind::Delta => not_applicable(
                "G5",
                format!(
                    "not applicable: the delta ships no vector, only {} tombstone(s) and {} \
                     foreign record(s), so there is no new vector to compare with its original",
                    content.tombstones, content.foreign
                ),
            ),
            _ => gate(
                "G5",
                false,
                format!("the {kind} ships no vector: its fidelity could not be checked"),
            ),
        };
    }
    let mut cosines = content.cosines.clone();
    cosines.sort_by(f64::total_cmp);
    let mut faults = Vec::new();
    if content.without_vector > 0 {
        faults.push(format!(
            "{} slot(s) have no vector in the warehouse",
            content.without_vector
        ));
    }
    if content.mismatched > 0 {
        faults.push(format!(
            "{} slot(s) are not their warehouse vector, encoded",
            content.mismatched
        ));
    }
    if content.alias_faults > 0 {
        faults.push(format!(
            "{} of {} alias(es) share a vector under the release's threshold, or one the \
             warehouse lacks",
            content.alias_faults, content.aliases
        ));
    }
    let non_finite = cosines.iter().filter(|cosine| !cosine.is_finite()).count();
    let measured = if cosines.is_empty() {
        faults.push(format!(
            "no vector of the {} slot(s) was sampled: the cosines could not be measured",
            content.slots
        ));
        None
    } else if non_finite > 0 {
        faults.push(format!(
            "{non_finite} of {} sampled cosine(s) are not finite",
            cosines.len()
        ));
        None
    } else {
        let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
        let p001 = cosines[((cosines.len() - 1) as f64 * 0.001) as usize];
        if !(mean >= min_mean && p001 >= min_p001) {
            faults.push(format!(
                "cosine mean {mean:.6} and p0.1 {p001:.6}, under {min_mean} and {min_p001}"
            ));
        }
        Some((mean, p001))
    };
    match measured {
        Some((mean, p001)) if faults.is_empty() => gate(
            "G5",
            true,
            format!(
                "{} slot(s) encode their vectors; on {} sampled, cosine mean {mean:.6}, \
                 p0.1 {p001:.6}{}",
                content.slots,
                cosines.len(),
                match content.alias_min {
                    Some(least) =>
                        format!("; {} alias(es), least cosine {least:.6}", content.aliases),
                    None => String::new(),
                }
            ),
        ),
        _ => gate("G5", false, faults.join("; ")),
    }
}

/// G7: a base is at most [`G7_MAX_BASE_BYTES`]; a delta at most [`G7_MAX_DELTA_RATIO`] of
/// its base, or it is published as a base.
fn g7(manifest: &ReleaseManifest, previous: Option<&Ledger>) -> Gate {
    let size = manifest.segment.size;
    match manifest.kind {
        PackageKind::Delta => match previous {
            Some(ledger) if ledger.manifest.base.size == 0 => gate(
                "G7",
                false,
                format!(
                    "the ledger records the v{} base as 0 bytes: the delta's size could not be \
                     checked against it",
                    ledger.manifest.base.library_version
                ),
            ),
            Some(ledger) => {
                let base = ledger.manifest.base.size;
                let ratio = size as f64 / base as f64;
                gate(
                    "G7",
                    ratio <= G7_MAX_DELTA_RATIO,
                    format!(
                        "the delta is {size} bytes, {ratio:.3} of the v{} base's {base}{}",
                        ledger.manifest.base.library_version,
                        if ratio <= G7_MAX_DELTA_RATIO {
                            ""
                        } else {
                            ": publish a base"
                        }
                    ),
                )
            }
            None => gate(
                "G7",
                false,
                "a delta's size is checked against its base: give the previous ledger".to_string(),
            ),
        },
        _ => gate(
            "G7",
            size <= G7_MAX_BASE_BYTES,
            format!("the base is {size} bytes, of at most {G7_MAX_BASE_BYTES}"),
        ),
    }
}

/// G8: assembling again gives the same segment, package, manifest and ledger.
fn g8(request: &VerifyRequest<'_>, manifest: &ReleaseManifest) -> Result<Gate, PackError> {
    let segment = Segment::open(&request.release_dir.join(SEGMENT_FILE))?;
    let codec = segment.codec();
    let keeps =
        |ledger: &Ledger| ledger.manifest.codec.params_sha256 == manifest.codec_params_sha256;
    let epoch = match (manifest.kind, request.previous) {
        (PackageKind::Base, Some(ledger)) if keeps(ledger) => EpochChoice::Previous,
        (PackageKind::Base, _) if codec.rotated().is_some() => EpochChoice::Given(codec.clone()),
        (PackageKind::Base, _) => EpochChoice::New(match codec.clip_q() {
            Some(clip_q) => CodecSpec::I8SymDim { clip_q },
            None => CodecSpec::parse(codec.name(), 1.0).map_err(malformed)?,
        }),
        _ => EpochChoice::Previous,
    };
    let scratch = &request.scratch_dir;
    if scratch.exists() {
        std::fs::remove_dir_all(scratch).map_err(crate::distribution::files::io_error(format!(
            "removing {}",
            scratch.display()
        )))?;
    }
    let again = assemble(&AssembleRequest {
        plan: request.plan,
        warehouse: request.warehouse,
        kind: manifest.kind,
        previous: request.previous,
        epoch,
        out_dir: scratch.clone(),
        created_at: manifest.created_at.clone(),
        built_by: manifest.built_by.clone(),
        vector_encoding: manifest
            .vector_encoding
            .clone()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|error| malformed(format!("invalid vector encoding: {error}")))?,
        // A base decided at its own ledger's threshold; a delta takes its chain's.
        alias_threshold: match manifest.kind {
            PackageKind::Delta => None,
            _ => {
                Ledger::open(request.release_dir, Some(manifest.to_library_version))?
                    .manifest
                    .alias_threshold
            }
        },
    });
    let same =
        |name: &str| -> Result<bool, PackError> {
            Ok(FileDigest::of(&request.release_dir.join(name))?
                == FileDigest::of(&scratch.join(name))?)
        };
    let verdict = match again {
        Err(error) => gate("G8", false, format!("assembling again failed: {error}")),
        Ok(report) => {
            let ledger = manifest_file_name(manifest.to_library_version);
            let mut differ = Vec::new();
            for name in [
                SEGMENT_FILE,
                RELEASE_FILE,
                "manifest.json",
                "payloads.json",
                &ledger,
            ] {
                if !same(name)? {
                    differ.push(name.to_string());
                }
            }
            if differ.is_empty() {
                gate(
                    "G8",
                    true,
                    format!(
                        "assembled again: segment SHA-256 {} and package digest {} alike",
                        report.manifest.segment.sha256, report.manifest.package_digest
                    ),
                )
            } else {
                gate(
                    "G8",
                    false,
                    format!("assembled again, {} differ", differ.join(", ")),
                )
            }
        }
    };
    let _ = std::fs::remove_dir_all(scratch);
    Ok(verdict)
}

/// G9: the package verifies for install, every payload byte read, under the digest the
/// manifest carries — which is its own.
fn g9(dir: &Path, manifest: &ReleaseManifest) -> Gate {
    let expectation = ArtifactExpectation::with_published_digest(
        manifest.identity.clone(),
        manifest.package_digest.clone(),
    );
    let verdict = IndexPackage::verify_for_install(dir, &expectation)
        .map_err(|error| error.to_string())
        .and_then(|_| {
            let segment = FileDigest::of(&dir.join(SEGMENT_FILE)).map_err(|e| e.to_string())?;
            if segment.sha256 != manifest.segment.sha256 || segment.size != manifest.segment.size {
                return Err("the segment is not the one the manifest names".to_string());
            }
            Ok(())
        });
    match verdict {
        Ok(()) => gate(
            "G9",
            true,
            format!(
                "verify_for_install passes; package digest {}",
                manifest.package_digest
            ),
        ),
        Err(reason) => gate("G9", false, reason),
    }
}

/// G10, reported rather than enforced: the base and every delta on it, this one included,
/// as a multiple of the base — past [`G10_MAX_GROWTH`] the next release should be a base.
fn g10(manifest: &ReleaseManifest, previous: Option<&Ledger>) -> Gate {
    let detail = match (manifest.kind, previous) {
        (PackageKind::Delta, Some(ledger)) if ledger.manifest.base.size == 0 => {
            "the ledger records a base of 0 bytes: growth unknown".to_string()
        }
        (PackageKind::Delta, Some(ledger)) => {
            let base = ledger.manifest.base.size;
            let chain = base + ledger.manifest.deltas_since_base + manifest.segment.size;
            let growth = chain as f64 / base as f64;
            format!(
                "base and deltas are {chain} bytes, {growth:.3} × the base{}",
                if growth <= G10_MAX_GROWTH {
                    ""
                } else {
                    ": the next release should be a base"
                }
            )
        }
        (PackageKind::Delta, None) => "no previous ledger: growth unknown".to_string(),
        _ => "a base starts a chain".to_string(),
    };
    gate("G10", true, detail)
}

/// The set a device holds after installing `chain` — assembled release directories, the
/// published state first and the new release last — into a new set at `dir`, which must
/// not hold one; opened with the runtime reader.
pub fn simulate_device(dir: &Path, chain: &[&Path]) -> Result<SegmentSet, SemanticSearchError> {
    for release in chain {
        let path = release.join(RELEASE_FILE);
        let unusable = |reason: String| ArtifactError::MetadataUnusable {
            path: path.display().to_string(),
            reason,
        };
        let json = std::fs::read_to_string(&path).map_err(|error| unusable(error.to_string()))?;
        let manifest: ReleaseManifest =
            serde_json::from_str(&json).map_err(|error| unusable(error.to_string()))?;
        install_package(
            dir,
            &InstallSource {
                segment: &release.join(SEGMENT_FILE),
                manifest_json: &json,
            },
            &InstallExpectation {
                identity: manifest.identity,
                published_manifest_sha256: Some(hex(&sha256(json.as_bytes()))),
            },
            &CancellationToken::new(),
        )?;
    }
    SegmentSet::open(dir)
}

/// Every record of `book` a scan of `set` reaches, `(key, hint)`, sorted and deduplicated:
/// the primary and extra records of live slots, and the foreign records that resolve to
/// one.
pub fn book_records(set: &SegmentSet, book: &str, out: &mut Vec<(ChunkKey, u32)>) {
    let mut records = Vec::new();
    set.book_occurrences(book, &mut records);
    out.clear();
    out.extend(records.into_iter().map(|(key, record)| (key, record.hint)));
    out.sort_unstable();
    out.dedup();
}

/// How much of a plan a set reaches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Coverage {
    pub records: u64,
    pub reachable: u64,
    /// The first record a scan does not reach, `(book, ordinal)`.
    pub first_unreachable: Option<(String, u32)>,
}

impl Coverage {
    /// True for a plan with no record.
    pub fn complete(&self) -> bool {
        self.records == self.reachable
    }
}

/// G3's count: windowed plans require the exact book/key/parent/window metadata;
/// legacy plans retain their key membership check. Holds one book at a time.
pub fn coverage(set: &SegmentSet, plan: &Plan) -> Coverage {
    let mut coverage = Coverage {
        records: 0,
        reachable: 0,
        first_unreachable: None,
    };
    let mut current = u32::MAX;
    let mut effective = Vec::new();
    let mut records = std::collections::HashSet::new();
    let mut keys = std::collections::HashSet::new();
    // The plan's keys at the width the set holds them.
    let narrow = set
        .segments()
        .first()
        .is_some_and(|segment| segment.key_len() < 16);
    let width = |key: ChunkKey| if narrow { key.narrowed() } else { key };
    // The short lines that share a neighbour's vector, by their own key.
    let mut aliased = std::collections::HashSet::new();
    for mut record in plan.records.occurrences() {
        record.key = width(record.key);
        record.anchor = width(record.anchor);
        if record.book != current {
            current = record.book;
            set.book_occurrences(plan.books.name(current), &mut effective);
            records.clear();
            keys.clear();
            aliased.clear();
            aliased.extend(
                effective
                    .iter()
                    .filter(|(_, row)| row.window == ALIAS_WINDOW)
                    .filter_map(|(_, row)| row.anchor),
            );
            keys.extend(effective.iter().map(|(key, _)| *key));
            records.extend(
                effective
                    .iter()
                    .map(|(key, row)| (*key, row.anchor, row.window)),
            );
        }
        coverage.records += 1;
        let reached = if plan.records.is_windowed() {
            records.contains(&(record.key, Some(record.anchor), record.window))
                || (record.window == 0 && aliased.contains(&record.key))
        } else {
            keys.contains(&record.key)
        };
        if reached {
            coverage.reachable += 1;
        } else if coverage.first_unreachable.is_none() {
            coverage.first_unreachable =
                Some((plan.books.name(record.book).to_string(), record.hint));
        }
    }
    coverage
}

/// The `f32` vectors of every key a set holds live, from the warehouse they were
/// assembled from: the exact scan a retrieval check (G6) compares the set's with.
pub struct ExactReference<'a> {
    warehouse: &'a Warehouse,
    /// `(warehouse record, key)`, in record order.
    entries: Vec<(u64, ChunkKey)>,
}

impl<'a> ExactReference<'a> {
    /// Every live key of `set`. Refused if the warehouse fails [`Warehouse::verify`] or
    /// lacks one's vector, or disagrees with the set's family or a live segment's passage
    /// package. An exact reference must come from the same export that made the vectors.
    pub fn new(set: &SegmentSet, warehouse: &'a Warehouse) -> Result<Self, PackError> {
        warehouse.identity().ensure_model(&set.identity().model)?;
        for segment in &set.info().segments {
            if segment.slots > segment.slots_dead
                && segment.provenance.passage_package != warehouse.identity().passage_package
            {
                return Err(malformed(format!(
                    "the warehouse's passage package does not match segment {}'s provenance",
                    segment.id
                )));
            }
        }
        warehouse.verify()?;
        let mut entries = Vec::new();
        for (seg, segment) in set.segments().iter().enumerate() {
            for slot in 0..segment.slot_count() {
                if set.deleted()[seg].is_set(slot) {
                    continue;
                }
                let key = segment.key(slot);
                let record = warehouse
                    .find_key_prefix(&key.0[..segment.key_len()])
                    .ok_or_else(|| {
                        malformed(format!(
                            "the warehouse holds no vector of key {}",
                            hex(&key.0)
                        ))
                    })?;
                entries.push((record, key));
            }
        }
        entries.sort_unstable();
        Ok(Self { warehouse, entries })
    }

    /// Keys it scans.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The `top_k` keys whose vectors' dot product with `query` is highest, best first,
    /// ties by key; on `threads` threads.
    pub fn top_k(&self, query: &[f32], top_k: usize, threads: usize) -> Vec<(ChunkKey, f32)> {
        let dim = self.warehouse.dim();
        let chunk = self.entries.len().div_ceil(threads.max(1)).max(1);
        let best = |entries: &[(u64, ChunkKey)]| {
            let mut heap: BinaryHeap<Reverse<Scored>> = BinaryHeap::with_capacity(top_k + 1);
            let mut vector = vec![0f32; dim];
            for (record, key) in entries {
                self.warehouse.vector(*record, &mut vector);
                let score = dot(&vector, query);
                heap.push(Reverse(Scored(score, *key)));
                if heap.len() > top_k {
                    heap.pop();
                }
            }
            heap.into_iter()
                .map(|Reverse(scored)| scored)
                .collect::<Vec<_>>()
        };
        let mut all: Vec<Scored> = std::thread::scope(|scope| {
            let workers: Vec<_> = self
                .entries
                .chunks(chunk)
                .map(|entries| scope.spawn(move || best(entries)))
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("a scan thread"))
                .collect()
        });
        all.sort_unstable_by(|a, b| b.cmp(a));
        all.truncate(top_k);
        all.into_iter()
            .map(|Scored(score, key)| (key, score))
            .collect()
    }

    /// The identical exact ranking for several queries, reading each warehouse vector
    /// once. Dot accumulation and score/key tie breaking are the scalar oracle's.
    pub fn top_k_many(
        &self,
        queries: &[&[f32]],
        top_k: usize,
        threads: usize,
    ) -> Vec<Vec<(ChunkKey, f32)>> {
        if queries.is_empty() || top_k == 0 {
            return vec![Vec::new(); queries.len()];
        }
        let dim = self.warehouse.dim();
        let chunk = self.entries.len().div_ceil(threads.max(1)).max(1);
        let best = |entries: &[(u64, ChunkKey)]| {
            let mut heaps: Vec<BinaryHeap<Reverse<Scored>>> = (0..queries.len())
                .map(|_| BinaryHeap::with_capacity(top_k + 1))
                .collect();
            let mut vector = vec![0f32; dim];
            for (record, key) in entries {
                self.warehouse.vector(*record, &mut vector);
                for (query, heap) in queries.iter().zip(heaps.iter_mut()) {
                    let candidate = Scored(dot(&vector, query), *key);
                    if heap.len() < top_k {
                        heap.push(Reverse(candidate));
                    } else if heap.peek().is_some_and(|Reverse(worst)| candidate > *worst) {
                        *heap.peek_mut().unwrap() = Reverse(candidate);
                    }
                }
            }
            heaps
                .into_iter()
                .map(|heap| heap.into_iter().map(|Reverse(s)| s).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let pieces = std::thread::scope(|scope| {
            let workers: Vec<_> = self
                .entries
                .chunks(chunk)
                .map(|entries| scope.spawn(move || best(entries)))
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("an exact batch scan thread"))
                .collect::<Vec<_>>()
        });
        (0..queries.len())
            .map(|q| {
                let mut all: Vec<Scored> = pieces
                    .iter()
                    .flat_map(|piece| piece[q].iter().copied())
                    .collect();
                all.sort_unstable_by(|a, b| b.cmp(a));
                all.truncate(top_k);
                all.into_iter()
                    .map(|Scored(score, key)| (key, score))
                    .collect()
            })
            .collect()
    }
}

/// A score and its key, ordered by score and then by key, reversed — so the better of two
/// equal scores is the lower key.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scored(f32, ChunkKey);

impl Eq for Scored {}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for lane in 0..8 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    lanes.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum::<f32>()
}

/// recall@k: the share of `exact`'s keys that `found` has too; 1.0 when `exact` is empty.
pub fn recall(found: &[ChunkKey], exact: &[ChunkKey]) -> f64 {
    if exact.is_empty() {
        return 1.0;
    }
    let found: std::collections::HashSet<&ChunkKey> = found.iter().collect();
    exact.iter().filter(|key| found.contains(key)).count() as f64 / exact.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g7_base_budget_includes_sixteen_decimal_gigabytes_and_rejects_one_byte_more() {
        use crate::distribution::package::PackageCounts;
        use crate::semantic::oxv::writer::{SegmentSpec, WrittenSegment};
        use crate::semantic::versioning::{test_identity, test_provenance};
        let identity = test_identity();
        for kind in [PackageKind::Base, PackageKind::Compacted] {
            for (size, expected) in [
                (3_500_000_001, true),
                (3_889_391_688, true),
                (3_999_999_999, true),
                (4_000_000_000, true),
                (4_000_000_001, true),
                (u64::from(u32::MAX), true),
                (9_132_695_040, true),
                (15_999_999_999, true),
                (16_000_000_000, true),
                (16_000_000_001, false),
                (u64::MAX, false),
            ] {
                let written = WrittenSegment {
                    path: PathBuf::new(),
                    size,
                    sha256: [0; 32],
                    segment_id: [0; 16],
                    spec: SegmentSpec {
                        kind,
                        identity_digest: identity.identity_digest(),
                        from_library_version: 0,
                        to_library_version: 38,
                        library_release_tag: "v38-size-boundary".to_string(),
                    },
                    counts: PackageCounts::default(),
                    clipped_components: 0,
                };
                let manifest = ReleaseManifest::for_segment(
                    &written,
                    &identity,
                    [0; 32],
                    test_provenance(),
                    String::new(),
                );
                let verdict = g7(&manifest, None);
                assert_eq!(
                    verdict.passed(),
                    expected,
                    "{kind:?}, {size}: {}",
                    verdict.detail
                );
                assert!(verdict.detail.contains("at most 16000000000"));
            }
        }
        assert_eq!(G7_MAX_DELTA_RATIO, 0.15);
    }

    /// G5 at the int8 floors.
    fn g5(content: &Content, kind: PackageKind) -> Gate {
        super::g5(content, kind, &Codec::i8_sym_vec(4).unwrap())
    }

    fn content(slots: u64, cosines: Vec<f64>) -> Content {
        Content {
            slots,
            tombstones: 3,
            foreign: 1,
            without_vector: 0,
            mismatched: 0,
            bad_scales: 0,
            clipped: 0,
            cosines,
            aliases: 0,
            alias_faults: 0,
            alias_min: None,
        }
    }

    /// Only a delta with no slot passes without a cosine; no mean is made up.
    #[test]
    fn g5_measures_what_there_is_and_fails_what_it_cannot() {
        let gate = g5(&content(0, Vec::new()), PackageKind::Delta);
        assert_eq!(
            (gate.passed(), gate.status),
            (true, GateStatus::NotApplicable)
        );
        assert_eq!(
            gate.detail,
            "not applicable: the delta ships no vector, only 3 tombstone(s) and 1 foreign \
             record(s), so there is no new vector to compare with its original"
        );

        for kind in [PackageKind::Base, PackageKind::Compacted] {
            let gate = g5(&content(0, Vec::new()), kind);
            assert_eq!((gate.passed(), gate.status), (false, GateStatus::Failed));
            assert_eq!(
                gate.detail,
                format!("the {kind} ships no vector: its fidelity could not be checked")
            );
        }

        for kind in [PackageKind::Base, PackageKind::Delta] {
            let gate = g5(&content(3, Vec::new()), kind);
            assert_eq!((gate.passed(), gate.status), (false, GateStatus::Failed));
            assert_eq!(
                gate.detail,
                "no vector of the 3 slot(s) was sampled: the cosines could not be measured"
            );
        }

        // A NaN mean is under no floor: it used to pass.
        for odd in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let gate = g5(&content(3, vec![1.0, odd, 1.0]), PackageKind::Base);
            assert_eq!((gate.passed(), gate.status), (false, GateStatus::Failed));
            assert_eq!(gate.detail, "1 of 3 sampled cosine(s) are not finite");
        }

        let gate = g5(&content(2, vec![1.0, 1.0]), PackageKind::Delta);
        assert_eq!((gate.passed(), gate.status), (true, GateStatus::Passed));
        assert_eq!(
            gate.detail,
            "2 slot(s) encode their vectors; on 2 sampled, cosine mean 1.000000, p0.1 1.000000"
        );
        let gate = g5(&content(2, vec![1.0, 0.9]), PackageKind::Base);
        assert_eq!((gate.passed(), gate.status), (false, GateStatus::Failed));
        assert_eq!(
            gate.detail,
            "cosine mean 0.950000 and p0.1 0.900000, under 0.9995 and 0.998"
        );
        let missing = Content {
            without_vector: 1,
            ..content(2, vec![1.0])
        };
        let gate = g5(&missing, PackageKind::Delta);
        assert_eq!(
            (gate.passed(), gate.detail.as_str()),
            (false, "1 slot(s) have no vector in the warehouse")
        );
    }

    #[test]
    fn a_gate_that_does_not_apply_is_no_failure() {
        let mut report = GateReport {
            segment_id: "s".to_string(),
            gates: vec![
                gate("G1", true, "a".to_string()),
                not_applicable("G5", "b".to_string()),
                gate("G7", false, "c".to_string()),
            ],
        };
        assert!(!report.passed());
        // The bytes gates.json is written with.
        assert_eq!(
            serde_json::to_string_pretty(&report).unwrap(),
            r#"{
  "segmentId": "s",
  "gates": [
    {
      "gate": "G1",
      "passed": true,
      "status": "passed",
      "detail": "a"
    },
    {
      "gate": "G5",
      "passed": true,
      "status": "notApplicable",
      "detail": "b"
    },
    {
      "gate": "G7",
      "passed": false,
      "status": "failed",
      "detail": "c"
    }
  ]
}"#
        );
        report.gates.pop();
        assert!(report.passed());
    }
}
