//! P5 part 2 transfer runner.
//!
//! Usage:
//!   p5_transfer <capture-dir> <manifest.json> <output-dir>
//!
//! Order is the protocol. The runner loads the part 1 manifest,
//! verifies every development session file checksum against it,
//! parses development sessions only, runs the leave-one-session-out
//! comparisons and regime groupings, freezes the candidate by the
//! declared selection rule, and only then verifies and parses the
//! confirmation sessions for the single confirmation read. Writes
//! `results.json` into `<output-dir>`. Raw captures stay local.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use toxicflow::evidence::sha256_file;
use toxicflow::predict::build_dataset;
use toxicflow::session_study::{
    records_from_manifest_json, session_baseline, validate_manifest, Partition, SessionRecord,
    P5_CONFIRMATION_SESSIONS,
};
use toxicflow::session_transfer::{
    leave_one_session_out, partition_counts, regime_groups, results_json, score_frozen,
    select_candidate, summarize_diffs, train_pooled, SessionBars, P5_BAR_MS, P5_HORIZON_BARS,
};
use toxicflow::storage::{read_quotes, read_trades};

fn verify_file(dir: &Path, name: &str, sha256: &str, bytes: u64) -> Result<(), String> {
    let (actual_sha, actual_bytes) = sha256_file(&dir.join(name))?;
    if actual_sha != sha256 || actual_bytes != bytes {
        return Err(format!(
            "{}: {name} does not match the manifest checksum",
            dir.display()
        ));
    }
    Ok(())
}

fn load_session(capture_dir: &Path, record: &SessionRecord) -> Result<SessionBars, String> {
    let dir: PathBuf = capture_dir.join(&record.id);
    verify_file(
        &dir,
        "trades.parquet",
        &record.trades_sha256,
        record.trades_bytes,
    )?;
    verify_file(
        &dir,
        "quotes.parquet",
        &record.quotes_sha256,
        record.quotes_bytes,
    )?;
    verify_file(&dir, "meta.json", &record.meta_sha256, record.meta_bytes)?;
    let trades = read_trades(dir.join("trades.parquet").to_str().unwrap())
        .map_err(|e| format!("{}: {e:?}", record.id))?;
    let quotes = read_quotes(dir.join("quotes.parquet").to_str().unwrap())
        .map_err(|e| format!("{}: {e:?}", record.id))?;
    if trades.len() != record.n_trades || quotes.len() != record.n_quotes {
        return Err(format!(
            "{}: parsed counts ({}, {}) disagree with the manifest ({}, {})",
            record.id,
            trades.len(),
            quotes.len(),
            record.n_trades,
            record.n_quotes
        ));
    }
    let first_bar_start = quotes[0].time_ms / P5_BAR_MS * P5_BAR_MS;
    let kept: Vec<_> = trades
        .iter()
        .filter(|trade| trade.time_ms >= first_bar_start)
        .cloned()
        .collect();
    let excluded_pre_quote_trades = trades.len() - kept.len();
    let bars = build_dataset(&quotes, &kept, P5_BAR_MS, P5_HORIZON_BARS)
        .map_err(|e| format!("{}: {e}", record.id))?;
    if bars.is_empty() {
        return Err(format!("{}: no labeled bars", record.id));
    }
    Ok(SessionBars {
        record: record.clone(),
        bars,
        excluded_pre_quote_trades,
    })
}

fn run(capture_dir: &Path, manifest_path: &Path, output_dir: &Path) -> Result<(), String> {
    let manifest_text = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|e| e.to_string())?;
    let records = records_from_manifest_json(&manifest)?;
    validate_manifest(&records, P5_CONFIRMATION_SESSIONS)
        .map_err(|failures| failures.join("\n"))?;
    let (n_development, n_confirmation) = partition_counts(&records);
    println!("manifest: {n_development} development, {n_confirmation} confirmation");

    // Development first. Confirmation parquet files are not opened
    // until the candidate is frozen below.
    let mut development = Vec::new();
    let mut baselines = Vec::new();
    for record in records
        .iter()
        .filter(|r| r.partition == Partition::Development)
    {
        let session = load_session(capture_dir, record)?;
        let dir = capture_dir.join(&record.id);
        let trades = read_trades(dir.join("trades.parquet").to_str().unwrap())
            .map_err(|e| format!("{}: {e:?}", record.id))?;
        let quotes = read_quotes(dir.join("quotes.parquet").to_str().unwrap())
            .map_err(|e| format!("{}: {e:?}", record.id))?;
        baselines.push(session_baseline(
            &record.id,
            &trades,
            &quotes,
            record.resyncs,
        )?);
        development.push(session);
    }
    let results = leave_one_session_out(&development);
    let loso_scores: Vec<_> = results.iter().map(|r| r.loso.clone()).collect();
    let development_summary = summarize_diffs(&loso_scores);
    let groups = regime_groups(&development, &baselines, &results);
    let candidate = select_candidate(&development_summary);
    let frozen = train_pooled(&development);
    println!(
        "development: mean paired diff {:+.4}, CI [{:+.4}, {:+.4}], sign-flip p {:.4}, ahead {}/{}",
        development_summary.mean_paired_diff,
        development_summary.session_bootstrap_ci.0,
        development_summary.session_bootstrap_ci.1,
        development_summary.sign_flip_p,
        development_summary.sessions_ahead,
        development_summary.sessions
    );
    println!("frozen candidate: {}", candidate.as_str());

    // The one confirmation read.
    let mut confirmation = Vec::new();
    for record in records
        .iter()
        .filter(|r| r.partition == Partition::Confirmation)
    {
        confirmation.push(load_session(capture_dir, record)?);
    }
    let confirmation_scores: Vec<_> = confirmation
        .iter()
        .map(|session| score_frozen(&frozen, session))
        .collect();
    let confirmation_summary = summarize_diffs(&confirmation_scores);
    println!(
        "confirmation (one read): mean paired diff {:+.4}, CI [{:+.4}, {:+.4}], sign-flip p {:.4}, ahead {}/{}",
        confirmation_summary.mean_paired_diff,
        confirmation_summary.session_bootstrap_ci.0,
        confirmation_summary.session_bootstrap_ci.1,
        confirmation_summary.sign_flip_p,
        confirmation_summary.sessions_ahead,
        confirmation_summary.sessions
    );

    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("cannot create {}: {e}", output_dir.display()))?;
    let artifact = results_json(
        &development,
        &results,
        &groups,
        &development_summary,
        candidate,
        &frozen,
        &confirmation,
        &confirmation_scores,
        &confirmation_summary,
    );
    let text = serde_json::to_string_pretty(&artifact).map_err(|e| e.to_string())?;
    std::fs::write(output_dir.join("results.json"), format!("{text}\n"))
        .map_err(|e| e.to_string())?;
    println!("wrote results.json to {}", output_dir.display());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: p5_transfer <capture-dir> <manifest.json> <output-dir>");
        return ExitCode::FAILURE;
    }
    match run(
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
