//! CPU-only source-encoding diagnostic. It does not certify native retrieval gates.
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::time::Instant;

use otzaria_semantic_search::distribution::vector_encoding::VectorEncoding;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: encoding_probe INPUT.f32 OUTPUT.scale-i8 ALGORITHM DIM".into());
    }
    let strategy = VectorEncoding::parse(&args[3]).map_err(io::Error::other)?;
    let dim: usize = args[4].parse()?;
    if dim == 0 || dim > 65536 {
        return Err("invalid dimension".into());
    }
    let source = File::open(&args[1])?;
    let size = source.metadata()?.len();
    if size % (dim as u64 * 4) != 0 {
        return Err("source contains an incomplete vector".into());
    }
    let records = size / (dim as u64 * 4);
    if records == 0 {
        return Err("empty source".into());
    }
    let mut input = BufReader::with_capacity(16 * 1024 * 1024, source);
    let target = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    let mut output = BufWriter::with_capacity(16 * 1024 * 1024, target);
    let mut raw = vec![0; dim * 4];
    let mut vector = vec![0.0f32; dim];
    let mut codes = vec![0; dim];
    let (mut sum_cosine, mut min_cosine, mut max_norm_error) = (0.0f64, 1.0f64, 0.0f64);
    let started = Instant::now();
    for _ in 0..records {
        input.read_exact(&mut raw)?;
        for (value, bytes) in vector.iter_mut().zip(raw.chunks_exact(4)) {
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
            if !value.is_finite() {
                return Err("non-finite source component".into());
            }
        }
        let scale = strategy.encode(&vector, &mut codes);
        let (mut d, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64);
        for (value, code) in vector.iter().zip(&codes) {
            let x = f64::from(*value);
            let y = f64::from(*code as i8) * f64::from(scale);
            d += x * y;
            xx += x * x;
            yy += y * y;
        }
        if xx <= 0.0 || yy <= 0.0 {
            return Err("zero-norm diagnostic vector".into());
        }
        let cosine = d / (xx * yy).sqrt();
        sum_cosine += cosine;
        min_cosine = min_cosine.min(cosine);
        max_norm_error = max_norm_error.max(((yy / xx).sqrt() - 1.0).abs());
        output.write_all(&scale.to_le_bytes())?;
        output.write_all(&codes)?;
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    println!(
        "{}",
        serde_json::json!({
            "algorithm":args[3],"records":records,"dim":dim,
            "mean_source_cosine":sum_cosine/records as f64,"min_source_cosine":min_cosine,
            "max_relative_norm_error":max_norm_error,"encoding_seconds":started.elapsed().as_secs_f64(),
            "scope":"CPU source-only diagnostic, not native G6 certification"
        })
    );
    Ok(())
}
