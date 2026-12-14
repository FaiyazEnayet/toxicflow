//! P5 part 1 baseline capture runner.
//!
//! Usage:
//!   p5_baseline <capture-dir> <output-dir>
//!
//! `<capture-dir>` holds one subdirectory per recorded session, each
//! with `meta.json`, `trades.parquet`, and `quotes.parquet`. Empty
//! directories from failed captures are reported and excluded. The
//! runner hashes every session file for the manifest, assigns the
//! predeclared chronological partition, and measures baseline
//! statistics on development sessions only. Confirmation session
//! parquet files are hashed for provenance and never parsed, so the
//! confirmation set stays untouched. Writes `manifest.json` and
//! `baseline.json` into `<output-dir>`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use toxicflow::evidence::sha256_file;
use toxicflow::session_study::{
    assign_partitions, baseline_json, manifest_json, regime_coverage, session_baseline,
    validate_manifest, Partition, SessionRecord, P5_CONFIRMATION_SESSIONS,
};
use toxicflow::storage::{read_quotes, read_trades};

fn run(capture_dir: &Path, output_dir: &Path) -> Result<(), String> {
    let mut session_dirs: Vec<PathBuf> = Vec::new();
    let entries = std::fs::read_dir(capture_dir)
        .map_err(|e| format!("cannot read {}: {e}", capture_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.path().is_dir() {
            session_dirs.push(entry.path());
        }
    }
    session_dirs.sort();

    let mut records: Vec<SessionRecord> = Vec::new();
    for dir in &session_dirs {
        let id = dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let meta_path = dir.join("meta.json");
        if !meta_path.exists() {
            println!("excluding {id}: no meta.json (failed capture)");
            continue;
        }
        let meta_text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("cannot read {}: {e}", meta_path.display()))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text)
            .map_err(|e| format!("cannot parse {}: {e}", meta_path.display()))?;
        let field = |key: &str| -> Result<i64, String> {
            meta.get(key)
                .and_then(serde_json::Value::as_i64)
                .ok_or_else(|| format!("{id}: meta.json missing {key}"))
        };
        let (trades_sha256, trades_bytes) = sha256_file(&dir.join("trades.parquet"))?;
        let (quotes_sha256, quotes_bytes) = sha256_file(&dir.join("quotes.parquet"))?;
        let (meta_sha256, meta_bytes) = sha256_file(&meta_path)?;
        let (t0_ms, t1_ms, n_trades, n_quotes, resyncs) = (
            field("t0_ms")?,
            field("t1_ms")?,
            field("n_trades")? as usize,
            field("n_quotes")? as usize,
            field("resyncs")? as u32,
        );
        records.push(SessionRecord {
            id,
            symbol: meta
                .get("symbol")
                .and_then(serde_json::Value::as_str)
                .ok_or("meta.json missing symbol")?
                .to_string(),
            t0_ms,
            t1_ms,
            n_trades,
            n_quotes,
            resyncs,
            trades_sha256,
            trades_bytes,
            quotes_sha256,
            quotes_bytes,
            meta_sha256,
            meta_bytes,
            partition: Partition::Development,
        });
    }
    records.sort_by_key(|record| record.t0_ms);
    assign_partitions(&mut records, P5_CONFIRMATION_SESSIONS);
    validate_manifest(&records, P5_CONFIRMATION_SESSIONS)
        .map_err(|failures| failures.join("\n"))?;

    let mut baselines = Vec::new();
    for record in records
        .iter()
        .filter(|record| record.partition == Partition::Development)
    {
        let dir = capture_dir.join(&record.id);
        let trades = read_trades(dir.join("trades.parquet").to_str().unwrap())
            .map_err(|e| format!("{}: {e:?}", record.id))?;
        let quotes = read_quotes(dir.join("quotes.parquet").to_str().unwrap())
            .map_err(|e| format!("{}: {e:?}", record.id))?;
        if trades.len() != record.n_trades || quotes.len() != record.n_quotes {
            return Err(format!(
                "{}: parsed counts ({}, {}) disagree with meta.json ({}, {})",
                record.id,
                trades.len(),
                quotes.len(),
                record.n_trades,
                record.n_quotes
            ));
        }
        baselines.push(session_baseline(
            &record.id,
            &trades,
            &quotes,
            record.resyncs,
        )?);
    }

    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("cannot create {}: {e}", output_dir.display()))?;
    let manifest =
        serde_json::to_string_pretty(&manifest_json(&records)).map_err(|e| e.to_string())?;
    let baseline =
        serde_json::to_string_pretty(&baseline_json(&baselines)).map_err(|e| e.to_string())?;
    std::fs::write(output_dir.join("manifest.json"), format!("{manifest}\n"))
        .map_err(|e| e.to_string())?;
    std::fs::write(output_dir.join("baseline.json"), format!("{baseline}\n"))
        .map_err(|e| e.to_string())?;

    let coverage = regime_coverage(&records);
    println!(
        "sessions {} ({} development, {} confirmation), trades {}, quotes {}, span {:.2} days",
        coverage.sessions,
        baselines.len(),
        P5_CONFIRMATION_SESSIONS,
        coverage.total_trades,
        coverage.total_quotes,
        coverage.span_days
    );
    println!(
        "wrote manifest.json and baseline.json to {}",
        output_dir.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: p5_baseline <capture-dir> <output-dir>");
        return ExitCode::FAILURE;
    }
    match run(Path::new(&args[1]), Path::new(&args[2])) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
