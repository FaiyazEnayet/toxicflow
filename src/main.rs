use std::error::Error;

use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use tokio_tungstenite::tungstenite::Message;

use toxicflow::metrics::{
    kyle_lambda, ofi_bars, ofi_events, volume_buckets, vpin, FlowBar, LiveVpin, Quote, Trade,
};
use toxicflow::robustness::{kyle_lambda_robust, lambda_tail_summary};
use toxicflow::{evidence, online, predict, recorder, replay, speed, storage, strategy};

/// Parse a strictly positive, finite float. The plain f64 parser
/// accepts `nan` and `inf`, and the `--flag=value` form accepts
/// negatives, so every numeric flag validates its range here, at
/// parse time, before any network, file, or journal work starts.
fn parse_positive_finite_f64(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("must be a positive finite number, got '{s}'"))
    }
}

/// Parse a non-negative, finite float. Zero stays allowed: a zero
/// drift margin is a strict threshold, not an invalid one.
fn parse_non_negative_finite_f64(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("must be a non-negative finite number, got '{s}'"))
    }
}

/// Parse a count of at least one. Zero buckets or a zero window
/// would otherwise produce an empty or silently clamped result
/// that still claims the requested parameter.
fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|_| format!("'{s}' is not a whole number"))?;
    if v >= 1 {
        Ok(v)
    } else {
        Err(format!("must be at least 1, got '{s}'"))
    }
}

/// Parse a bar width of at least one millisecond. A zero or
/// negative width would otherwise divide by zero or build a
/// nonsense bar grid.
fn parse_positive_i64(s: &str) -> Result<i64, String> {
    let v: i64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a whole number"))?;
    if v >= 1 {
        Ok(v)
    } else {
        Err(format!("must be at least 1, got '{s}'"))
    }
}

#[derive(Parser)]
#[command(name = "toxicflow", about = "Order-flow toxicity on free crypto data")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Record a live session from Binance market data to parquet.
    Record {
        #[arg(long, default_value = "BTCUSDT")]
        symbol: String,
        #[arg(long, default_value_t = 15.0, value_parser = parse_positive_finite_f64)]
        minutes: f64,
        #[arg(long, default_value = "data/session")]
        out: String,
    },
    /// Analyze a recorded session: toxicity metrics, prediction, MM demo.
    Analyze {
        dir: String,
        #[arg(long, default_value_t = 50, value_parser = parse_positive_usize)]
        buckets: usize,
        #[arg(long, default_value_t = 20, value_parser = parse_positive_usize)]
        window: usize,
        /// Absolute bucket volume in base units (overrides --buckets).
        /// The literature calibrates V to ~1/50 of daily volume; on short
        /// sessions the default 50-bucket split makes small, noisy buckets.
        #[arg(long, value_parser = parse_positive_finite_f64)]
        bucket_btc: Option<f64>,
    },
    /// Rebuild a session directory (trades and quotes) from a journal
    /// fixture in JSON-lines form, so the existing export command can
    /// regenerate the report offline from raw recorded events.
    JournalToSession {
        journal: String,
        out: String,
        /// Accept a legacy journal whose first depth update after a
        /// snapshot skips missing bridging updates (pre-bridging
        /// recordings such as the tf7 fixture). Strict by default.
        #[arg(long)]
        allow_legacy_gapped_join: bool,
    },
    /// Replay a journal fixture in JSON-lines form through the typed
    /// as-of event-sourced engine: print the replay digest, the
    /// validity at the end, the resync intervals, and every L2
    /// unavailability. Two clean runs on the same journal print the
    /// same digest.
    Replay {
        /// Fixture journal to replay.
        #[arg(long)]
        journal: String,
        /// Accept a legacy gapped snapshot join; strict by default.
        #[arg(long)]
        allow_legacy_gapped_join: bool,
    },
    /// Validate a recorded session journal directory: segment
    /// SHA-256 hashes and row counts for the capture log, payload
    /// checksums, sequence contiguity, depth update-id continuity,
    /// and the snapshot straddle rule for every snapshot. Prints one
    /// log line per fact and exits non-zero on any violation.
    ValidateJournal {
        /// Session journal directory (the journal/ folder a recording
        /// writes).
        dir: String,
    },
    /// Build a versioned evidence manifest for a rebuilt session and
    /// its export: capture interval and chunk edges, endpoints,
    /// software SHA, input hashes, resync and gap accounting,
    /// parameter and label definitions, output hashes, and the
    /// dependency lock hash.
    Evidence {
        /// Fixture journal the session was rebuilt from.
        #[arg(long)]
        journal: String,
        /// Rebuilt session directory.
        #[arg(long)]
        session: String,
        /// Export directory.
        #[arg(long)]
        export: String,
        /// Experiment id for the manifest.
        #[arg(long)]
        experiment_id: String,
        /// Where to write the manifest JSON.
        #[arg(long)]
        out: String,
        /// Source session directory name, e.g. session-20261108-160454-utc.
        #[arg(long)]
        source_session: String,
        /// Source session id from the journal, e.g. btcusdt-1794153894158.
        #[arg(long)]
        source_session_id: String,
    },
    /// Verify an evidence manifest against the repo and a rebuilt
    /// session plus export: re-hashes every input and output and
    /// re-checks the expected numbers within tolerance. Prints every
    /// mismatch and exits non-zero when any check fails.
    EvidenceVerify {
        /// Evidence manifest to verify.
        #[arg(long)]
        manifest: String,
        /// Rebuilt session directory.
        #[arg(long)]
        session: String,
        /// Export directory.
        #[arg(long)]
        export: String,
    },
    /// Shadow-only online drift and calibration monitor (A4): load a
    /// saved fold model read-only, replay a journal fixture, compare
    /// live-prefix scoring against the deterministic offline replay,
    /// mature delayed labels, and print the quality state. Reads
    /// only; places no orders and writes no files.
    Monitor {
        /// Fixture journal to replay.
        #[arg(long)]
        journal: String,
        /// Saved fold_models.json from the N4 ledger writer.
        #[arg(long)]
        fold_models: String,
        /// Fold index to load from the file.
        #[arg(long, default_value_t = 0)]
        fold: usize,
        /// Bar width in milliseconds.
        #[arg(long, default_value_t = 10_000, value_parser = parse_positive_i64)]
        bar_ms: i64,
        /// Brier margin above the offline baseline that counts as drift.
        #[arg(long, default_value_t = 0.05, value_parser = parse_non_negative_finite_f64)]
        drift_margin: f64,
    },
    /// Terminal dashboard: rolling VPIN and book imbalance, live.
    Live {
        #[arg(long, default_value = "BTCUSDT")]
        symbol: String,
    },
    /// Export analyzer intermediates (VPIN, Kyle lambda, OFI, calibration,
    /// summary) as CSV + JSON for the scripts/dashboard.py dashboard.
    Export {
        dir: String,
        #[arg(long, default_value = "runs/dashboard_data")]
        out: String,
        #[arg(long, default_value_t = 50, value_parser = parse_positive_usize)]
        buckets: usize,
        #[arg(long, default_value_t = 20, value_parser = parse_positive_usize)]
        window: usize,
        /// Absolute bucket volume in base units (overrides --buckets).
        #[arg(long, value_parser = parse_positive_finite_f64)]
        bucket_btc: Option<f64>,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Record {
            symbol,
            minutes,
            out,
        } => {
            println!("recording {symbol} for {minutes} min -> {out}");
            let meta = recorder::record_session(&symbol, minutes, &out).await?;
            println!(
                "done: {} trades, {} quotes, {} resyncs",
                meta.n_trades, meta.n_quotes, meta.resyncs
            );
        }
        Cmd::Analyze {
            dir,
            buckets,
            window,
            bucket_btc,
        } => analyze(&dir, buckets, window, bucket_btc)?,
        Cmd::Export {
            dir,
            out,
            buckets,
            window,
            bucket_btc,
        } => export_session(&dir, &out, buckets, window, bucket_btc)?,
        Cmd::JournalToSession {
            journal,
            out,
            allow_legacy_gapped_join,
        } => journal_to_session(&journal, &out, allow_legacy_gapped_join)?,
        Cmd::Replay {
            journal,
            allow_legacy_gapped_join,
        } => replay_journal(&journal, allow_legacy_gapped_join)?,
        Cmd::ValidateJournal { dir } => validate_journal(&dir)?,
        Cmd::Monitor {
            journal,
            fold_models,
            fold,
            bar_ms,
            drift_margin,
        } => monitor(&journal, &fold_models, fold, bar_ms, drift_margin)?,
        Cmd::Evidence {
            journal,
            session,
            export,
            experiment_id,
            out,
            source_session,
            source_session_id,
        } => build_evidence(
            &journal,
            &session,
            &export,
            &experiment_id,
            &out,
            &source_session,
            &source_session_id,
        )?,
        Cmd::EvidenceVerify {
            manifest,
            session,
            export,
        } => verify_evidence(&manifest, &session, &export)?,
        Cmd::Live { symbol } => live_dashboard(&symbol).await?,
    }
    Ok(())
}

fn percentile(mut xs: Vec<f64>, p: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Clamp the rounded position into [0, len - 1]: p is a fraction in
    // [0, 1], but an out-of-range p must never index past the end.
    let pos = (p * (xs.len() - 1) as f64).round();
    xs[pos.clamp(0.0, (xs.len() - 1) as f64) as usize]
}

fn analyze(
    dir: &str,
    n_buckets: usize,
    window: usize,
    bucket_btc: Option<f64>,
) -> Result<(), Box<dyn Error>> {
    let trades = storage::read_trades(&format!("{dir}/trades.parquet"))?;
    let quotes = storage::read_quotes(&format!("{dir}/quotes.parquet"))?;
    println!("session: {} trades, {} quotes", trades.len(), quotes.len());
    if trades.is_empty() || quotes.is_empty() {
        return Ok(());
    }
    let secs = (trades.last().unwrap().time_ms - trades.first().unwrap().time_ms) as f64 / 1000.0;
    let vol: f64 = trades.iter().map(|t| t.qty).sum();
    println!("span: {secs:.1}s, volume: {vol:.3} base units");

    // VPIN
    let bk = match bucket_btc {
        Some(v) => {
            println!("\nVPIN bucket volume: {v} base units (explicit)");
            toxicflow::metrics::volume_buckets_sized(&trades, v)
        }
        None => {
            println!("\nVPIN: {n_buckets} equal-volume buckets");
            volume_buckets(&trades, n_buckets)
        }
    };
    let vp = vpin(&bk, window);
    let vals: Vec<f64> = vp.iter().map(|(_, v)| *v).collect();
    println!(
        "VPIN ({} buckets, window {window}): mean {:.3}, p90 {:.3}, max {:.3}, last {:.3}",
        bk.len(),
        vals.iter().sum::<f64>() / vals.len() as f64,
        percentile(vals.clone(), 0.9),
        vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        vals.last().copied().unwrap_or(f64::NAN),
    );

    // Kyle's lambda on 10s bars
    let bars = flow_bars(&trades, &quotes, 10_000);
    let lam = kyle_lambda(&bars, 60);
    let lams: Vec<f64> = lam.iter().filter_map(|x| x.map(|(l, _)| l)).collect();
    if !lams.is_empty() {
        println!(
            "Kyle lambda (10s bars, 60-bar window): mean {:.6} price/vol, last {:.6}",
            lams.iter().sum::<f64>() / lams.len() as f64,
            lams.last().copied().unwrap_or(f64::NAN),
        );
    }

    // OFI
    let ev = ofi_events(&quotes);
    let ob = ofi_bars(&quotes, &ev, 10_000)?;
    let ofis: Vec<f64> = ob.iter().map(|b| b.1).collect();
    let m = ofis.iter().sum::<f64>() / ofis.len() as f64;
    let sd = (ofis.iter().map(|x| (x - m).powi(2)).sum::<f64>() / ofis.len() as f64).sqrt();
    println!("OFI per 10s bar: mean {m:+.4}, std {sd:.4}");

    // observational OFI-price response (order flow and prices are
    // measured from the same quote stream; the session has no news
    // timestamps, so the response is an association, not an
    // identified effect)
    let speed_cfg = speed::SpeedConfig::default();
    match speed::analyze_session_speed(dir, &quotes, &speed_cfg) {
        Some(s) => {
            println!(
                "\nOFI-price response, inclusive baseline (1s bars, response to a 1 SD OFI shock, bps):"
            );
            let curve: Vec<String> = s
                .horizons_s
                .iter()
                .zip(s.response_bps.iter())
                .map(|(h, r)| format!("{h:.0}s {r:+.2}"))
                .collect();
            println!("  {}", curve.join("  "));
            println!("OFI-price response, post-bar baseline (0s is zero by construction):");
            let post: Vec<String> = s
                .horizons_s
                .iter()
                .zip(s.post_response_bps.iter())
                .map(|(h, r)| format!("{h:.0}s {r:+.2}"))
                .collect();
            println!("  {}", post.join("  "));
            match (s.tau_s, s.half_life_s, s.r_inf_bps) {
                (Some(tau), Some(half), Some(rinf)) => println!(
                    "  exponential adjustment fit: long-run {rinf:+.2} bps, tau {tau:.1}s, half-life {half:.1}s (R^2 {:.3})",
                    s.fit_r_squared.unwrap_or(f64::NAN)
                ),
                _ => println!(
                    "  exponential adjustment fit not reported: {}",
                    s.fit_failure.as_deref().unwrap_or("unknown reason")
                ),
            }
        }
        None => println!("\nOFI-price response: session too short or no OFI variation"),
    }

    // prediction
    println!("\nshort-horizon prediction (10s bars, 30s horizon):");
    let ds = predict::build_dataset(&quotes, &trades, 10_000, 3)?;
    match predict::walk_forward(&ds, 4, 3) {
        Some(rep) => {
            // E4: the headline spread is inter-fold variability, not
            // a per-row dispersion printed as if it were an
            // interval; every rate names its denominator.
            println!(
                "  accuracy {:.3} (fold SD {:.3}, SE {:.3}; block-bootstrap 95% CI [{:.3}, {:.3}]) vs trained-majority baseline {:.3} ({} labeled rows, {} held-out predictions, {} folds)",
                rep.accuracy,
                rep.accuracy_std,
                rep.accuracy_se_folds,
                rep.accuracy_ci.0,
                rep.accuracy_ci.1,
                rep.baseline,
                rep.n_labeled,
                rep.n_oos,
                rep.n_folds
            );
            println!(
                "  brier {:.4}, log loss {:.4} | held-out classes: {} positive / {} negative of {} | {} rows never scored",
                rep.brier, rep.log_loss, rep.n_pos_oos, rep.n_neg_oos, rep.n_oos, rep.n_unscored
            );
            for f in &rep.per_fold {
                println!(
                    "    fold {}: accuracy {:.3} vs baseline {:.3}, brier {:.4}, log loss {:.4} (n={})",
                    f.fold, f.accuracy, f.baseline_accuracy, f.brier, f.log_loss, f.n_test
                );
            }
            println!("  calibration (pred -> realized):");
            for (mp, rl, n) in &rep.calibration {
                println!("    {mp:.3} -> {rl:.3}  (n={n})");
            }
        }
        None => println!("  not enough bars for evaluation"),
    }

    // P2 normalized-flow features: the v3 frame (B3) against the
    // full v4 frame (B5) on the same decision rows. The full
    // ablation grid lives in experiments/p2.
    println!("\nnormalized-flow features (P2, 10s bars, 30s horizon):");
    let p2 = predict::build_p2_dataset(&quotes, &trades, 10_000, 3);
    match (
        predict::walk_forward_p2(&p2, predict::P2_B3_COLS, predict::P2Control::Off, 4, 3),
        predict::walk_forward_p2(&p2, predict::P2_B5_COLS, predict::P2Control::Off, 4, 3),
    ) {
        (Some(b3), Some(b5)) => {
            println!(
                "  B3 v3 frame: accuracy {:.3} vs baseline {:.3}, brier {:.4}, log loss {:.4}",
                b3.accuracy, b3.baseline, b3.brier, b3.log_loss
            );
            println!(
                "  B5 v4 frame: accuracy {:.3} vs baseline {:.3}, brier {:.4}, log loss {:.4} ({} labeled rows, {} held-out predictions)",
                b5.accuracy, b5.baseline, b5.brier, b5.log_loss, b5.n_labeled, b5.n_oos
            );
            println!(
                "  delta (B5 - B3): accuracy {:+.3}, brier {:+.4}, log loss {:+.4}",
                b5.accuracy - b3.accuracy,
                b5.brier - b3.brier,
                b5.log_loss - b3.log_loss
            );
        }
        _ => println!("  not enough bars for evaluation"),
    }

    // toxicity-gated MM demo
    println!("\nmarket-making demo (toy fill model, NOT a strategy):");
    let cfg = strategy::MmConfig::default();
    match strategy::run_mm(&quotes, &trades, &cfg) {
        Some(r) => println!(
            "  pnl open {:+.4}, pnl gated {:+.4} | gated {}/{}s ({:.0}%) | turnover {:.1}",
            r.pnl_open,
            r.pnl_gated,
            r.seconds_gated,
            r.seconds_scored,
            100.0 * r.seconds_gated as f64 / r.seconds_scored as f64,
            r.turnover,
        ),
        None => println!("  insufficient data"),
    }

    // P4 adverse-selection markout laboratory: observable post-trade
    // markouts plus conservative fill bounds. Synthetic fills are not
    // validation, and nothing here is a maker strategy.
    println!("\nadverse-selection markout laboratory (30s horizon, observable only):");
    match strategy::markout_lab(&quotes, &trades, &cfg, 30_000, 0.0) {
        Some(lab) => {
            let m = &lab.markout;
            for (label, s) in [("buy", &m.buy), ("sell", &m.sell)] {
                match (s.mean_markout_bps, s.ci_lo_bps, s.ci_hi_bps) {
                    (Some(mean), Some(lo), Some(hi)) => println!(
                        "  markout {label}: {mean:+.2} bps, 95% CI [{lo:+.2}, {hi:+.2}] ({}/{} covered, mean spread {:.4})",
                        s.n_covered,
                        s.n_candidates,
                        s.mean_spread.unwrap_or(f64::NAN),
                    ),
                    (Some(mean), _, _) => println!(
                        "  markout {label}: {mean:+.2} bps, no interval (n={}) ({}/{} covered, mean spread {:.4})",
                        s.n_covered, s.n_covered, s.n_candidates,
                        s.mean_spread.unwrap_or(f64::NAN),
                    ),
                    _ => println!(
                        "  markout {label}: no covered trades ({}/{} covered)",
                        s.n_covered, s.n_candidates
                    ),
                }
            }
            let f = &lab.fill_bounds;
            println!(
                "  fill bounds over {} scored seconds (coverage {:.0}%): no-fill {}, impossible {}, uncertain-queue {}, possible {}; worst-case fill {:.3}, best-case fill {:.3} -> {}",
                f.seconds_scored,
                100.0 * f.coverage,
                f.n_no_fill,
                f.n_impossible,
                f.n_uncertain,
                f.n_possible,
                f.worst_case_fill,
                f.best_case_fill,
                if f.fill_claim_supported {
                    "fill-based PnL claim supported (no fill possible)"
                } else {
                    "fill-based PnL claim unsupported under worst-case fills"
                },
            );
            let cmp = &lab.filters;
            println!(
                "  filters at equal opportunity ({} scored seconds):",
                cmp.seconds_scored
            );
            for o in [cmp.always_active, cmp.activity_only, cmp.selective] {
                let markout = o
                    .mean_adverse_markout_bps
                    .map(|v| format!("{v:+.2} bps (n={})", o.n_markout_trades))
                    .unwrap_or_else(|| "no covered trades".to_string());
                println!(
                    "    {}: {}/{}s active, best-case fill {:.3}, mean adverse markout {markout}",
                    o.name, o.seconds_active, cmp.seconds_scored, o.best_case_fill,
                );
            }
        }
        None => println!("  insufficient data"),
    }
    Ok(())
}

fn write_csv(path: &str, header: &str, rows: &[String]) -> Result<(), Box<dyn Error>> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "{header}")?;
    for r in rows {
        writeln!(f, "{r}")?;
    }
    Ok(())
}

/// Export analyzer intermediates as CSV + JSON for the dashboard script.
/// Reuses the exact same metric functions as `analyze`; it only changes
/// the output format, not the computation.
/// Build an evidence manifest for a rebuilt session and its export.
fn build_evidence(
    journal: &str,
    session: &str,
    export: &str,
    experiment_id: &str,
    out: &str,
    source_session: &str,
    source_session_id: &str,
) -> Result<(), Box<dyn Error>> {
    let repo_root = std::env::current_dir()?;
    let repo_root = std::fs::canonicalize(&repo_root).unwrap_or(repo_root);
    let journal_path = std::fs::canonicalize(journal)
        .map_err(|e| format!("cannot resolve journal {journal}: {e}"))?;
    let git_sha = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&repo_root)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    if git_sha.len() != 40 || !git_sha.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("cannot determine the software commit: run from a git checkout".into());
    }
    let rustc_version = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let manifest = evidence::build_evidence_manifest(&evidence::EvidenceBuild {
        experiment_id: experiment_id.to_string(),
        title: "Reproducible raw-to-report experiment from a real recorded session slice"
            .to_string(),
        journal: journal_path,
        session_dir: std::path::PathBuf::from(session),
        export_dir: std::path::PathBuf::from(export),
        repo_root,
        source_session: source_session.to_string(),
        source_session_id: source_session_id.to_string(),
        git_sha,
        rustc_version,
    })?;
    if let Some(parent) = std::path::Path::new(out).parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out, serde_json::to_string_pretty(&manifest)?)?;
    println!("evidence manifest -> {out} (experiment {experiment_id})");
    Ok(())
}

/// Verify an evidence manifest; exit non-zero with every failure named.
fn verify_evidence(manifest: &str, session: &str, export: &str) -> Result<(), Box<dyn Error>> {
    let repo_root = std::env::current_dir()?;
    let text = std::fs::read_to_string(manifest)?;
    let value: serde_json::Value = serde_json::from_str(&text)?;
    let failures = evidence::verify_manifest(
        &value,
        &repo_root,
        std::path::Path::new(session),
        std::path::Path::new(export),
    );
    if failures.is_empty() {
        println!("evidence manifest verifies: {manifest}");
        Ok(())
    } else {
        for f in &failures {
            eprintln!("evidence failure: {f}");
        }
        Err(format!(
            "evidence manifest failed verification with {} failure(s)",
            failures.len()
        )
        .into())
    }
}

/// Shadow-only monitor report (A4): load the journal and one saved
/// fold model, run the monitor, and print the quality state. Reads
/// only; places no orders and writes no files.
fn monitor(
    journal: &str,
    fold_models: &str,
    fold: usize,
    bar_ms: i64,
    drift_margin: f64,
) -> Result<(), Box<dyn Error>> {
    let records = storage::load_journal_jsonl(std::path::Path::new(journal))?;
    let model = online::ReadOnlyModel::from_file(std::path::Path::new(fold_models), fold)
        .map_err(|e| format!("cannot load fold model: {e}"))?;
    let report = online::run_monitor_checked(&records, &model, bar_ms, drift_margin)?;
    let sha12 = report
        .dataset_sha256
        .get(..12)
        .unwrap_or(&report.dataset_sha256);
    println!(
        "monitor: model {} fold {} (dataset sha {})",
        report.model_schema, report.fold, sha12
    );
    println!(
        "source: {} records, {} dataset rows, {} matured labels, {} pending",
        records.len(),
        report.n_rows,
        report.n_matured,
        report.n_pending
    );
    println!(
        "live vs replay: max |diff| {:.3e} over {} prefixes (tolerance {:.0e})",
        report.max_live_replay_diff,
        report.n_prefixes_compared,
        online::LIVE_REPLAY_TOL
    );
    match report.brier {
        Some(b) => println!(
            "calibration: matured brier {b:.4} vs offline {:.4} (margin {drift_margin})",
            report.expected_brier
        ),
        None => println!("calibration: no matured labels yet"),
    }
    match &report.state {
        online::QualityState::Healthy { brier, n_matured } => println!(
            "quality: healthy (brier {brier:.4}, {n_matured} matured labels)"
        ),
        online::QualityState::DriftSuspected {
            brier,
            expected_brier,
            n_matured,
        } => println!(
            "quality: drift suspected (brier {brier:.4} vs offline {expected_brier:.4}, {n_matured} matured labels)"
        ),
        online::QualityState::Unreliable { reason } => {
            println!("quality: unreliable: {reason}")
        }
        online::QualityState::InsufficientData { n_matured } => println!(
            "quality: insufficient data ({n_matured} matured labels)"
        ),
    }
    println!("note: real drift rates remain unvalidated until independent sessions");
    Ok(())
}

/// Replay a journal fixture through the typed as-of engine and print
/// the replay digest, the end validity, the resync intervals, and the
/// L2 unavailability log. The digest line is first and stable: two
/// clean runs on the same journal print the same digest.
fn replay_journal(journal: &str, allow_legacy_gapped_join: bool) -> Result<(), Box<dyn Error>> {
    let records = storage::load_journal_jsonl(std::path::Path::new(journal))?;
    let mode = if allow_legacy_gapped_join {
        storage::JoinMode::LegacyDegraded
    } else {
        storage::JoinMode::Strict
    };
    let outcome = replay::replay_with_mode(&records, mode);
    println!("digest: {}", outcome.digest);
    println!(
        "replay: {} records, {} touch features, {} imbalance features, {} trades, {} quotes, {} resync intervals, {} features while invalid, validity: {}, source_complete: {}",
        outcome.records_applied,
        outcome.touches.len(),
        outcome.imbalances.len(),
        outcome.trades.len(),
        outcome.quotes.len(),
        outcome.resyncs.len(),
        outcome.features_while_invalid,
        match &outcome.validity {
            replay::Validity::Valid => "valid".to_string(),
            replay::Validity::Invalid(reason) => format!("invalid: {}", reason.describe()),
        },
        outcome.source_complete,
    );
    for interval in &outcome.resyncs {
        println!(
            "resync: seq {} to {} ({})",
            interval.start_seq,
            interval
                .end_seq
                .map(|s| s.to_string())
                .unwrap_or_else(|| "end of journal".to_string()),
            interval.reason.describe(),
        );
    }
    for line in &outcome.log {
        println!("{line}");
    }
    Ok(())
}

/// Validate a session journal directory and print the capture-log
/// report. Any violation is a non-zero exit after the report prints,
/// so a capture script can gate on the exit code and still keep the
/// segment hashes and diagnostics.
fn validate_journal(dir: &str) -> Result<(), Box<dyn Error>> {
    let report = storage::validate_journal_dir(std::path::Path::new(dir))?;
    print!("{}", report.render_log());
    if report.is_valid() {
        Ok(())
    } else {
        Err(format!(
            "journal validation failed with {} violation(s)",
            report.violations.len()
        )
        .into())
    }
}

/// Rebuild a recorded session directory from a journal fixture: replay
/// the journal into trades and quotes and write the same parquet files
/// a live recording writes, plus a meta file naming the journal the
/// session came from. The rebuilt directory feeds `export` unchanged.
fn journal_to_session(
    journal: &str,
    out: &str,
    allow_legacy_gapped_join: bool,
) -> Result<(), Box<dyn Error>> {
    let records = storage::load_journal_jsonl(std::path::Path::new(journal))?;
    let digest = storage::journal_digest(&records);
    let symbol = records
        .iter()
        .find_map(|r| match r {
            storage::JournalRecord::SessionStart { symbol } => Some(symbol.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "BTCUSDT".to_string());
    let mode = if allow_legacy_gapped_join {
        storage::JoinMode::LegacyDegraded
    } else {
        storage::JoinMode::Strict
    };
    let (trades, quotes) = storage::reconstruct_session_with_mode(&records, mode)?;
    if trades.is_empty() || quotes.is_empty() {
        return Err("empty session".into());
    }
    std::fs::create_dir_all(out)?;
    storage::write_trades(&format!("{out}/trades.parquet"), &trades)?;
    storage::write_quotes(&format!("{out}/quotes.parquet"), &quotes)?;
    let meta = serde_json::json!({
        "symbol": symbol,
        "n_trades": trades.len(),
        "n_quotes": quotes.len(),
        "journal": journal,
        "journal_digest": digest,
    });
    std::fs::write(
        format!("{out}/meta.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    println!(
        "rebuilt session -> {out} ({} trades, {} quotes, journal digest {digest})",
        trades.len(),
        quotes.len()
    );
    Ok(())
}

/// Forward mid return in basis points from bar `i` to bar
/// `i + horizon_bars`, or NaN when the return would cross a missing
/// bar. Every bar from `i` through the horizon bar must be
/// observed: bars with no quotes carry a stale mid forward in the
/// OFI bar grid, and a return measured across them would present a
/// move that happened during an outage (or across a segment
/// boundary, which `bar_status` also marks unobserved) as if it
/// were the horizon return of bar `i`. The dashboard drops NaN
/// forward returns, so a missing stretch contributes no point.
fn forward_return_bps(mids: &[f64], observed: &[bool], i: usize, horizon_bars: usize) -> f64 {
    let Some(end) = i.checked_add(horizon_bars) else {
        return f64::NAN;
    };
    if end >= mids.len() || end >= observed.len() {
        return f64::NAN;
    }
    if !observed[i..=end].iter().all(|&o| o) {
        return f64::NAN;
    }
    let (from, to) = (mids[i], mids[end]);
    if !from.is_finite() || !to.is_finite() || from == 0.0 {
        return f64::NAN;
    }
    (to / from - 1.0) * 1e4
}

fn export_session(
    dir: &str,
    out: &str,
    n_buckets: usize,
    window: usize,
    bucket_btc: Option<f64>,
) -> Result<(), Box<dyn Error>> {
    let trades = storage::read_trades(&format!("{dir}/trades.parquet"))?;
    let quotes = storage::read_quotes(&format!("{dir}/quotes.parquet"))?;
    if trades.is_empty() || quotes.is_empty() {
        return Err("empty session".into());
    }
    std::fs::create_dir_all(out)?;
    let secs = (trades.last().unwrap().time_ms - trades.first().unwrap().time_ms) as f64 / 1000.0;
    let vol: f64 = trades.iter().map(|t| t.qty).sum();
    let buy_vol: f64 = trades
        .iter()
        .filter(|t| !t.is_buyer_maker)
        .map(|t| t.qty)
        .sum();
    let lo = trades.iter().map(|t| t.price).fold(f64::INFINITY, f64::min);
    let hi = trades
        .iter()
        .map(|t| t.price)
        .fold(f64::NEG_INFINITY, f64::max);

    // VPIN series
    let bk = match bucket_btc {
        Some(v) => toxicflow::metrics::volume_buckets_sized(&trades, v),
        None => volume_buckets(&trades, n_buckets),
    };
    let vp = vpin(&bk, window);
    write_csv(
        &format!("{out}/vpin.csv"),
        "time_ms,vpin",
        &vp.iter()
            .map(|(t, v)| format!("{t},{v:.6}"))
            .collect::<Vec<_>>(),
    )?;

    // Kyle's lambda series on 10s bars, with per-window valid
    // counts and tail flags (E5): a window cut short by a feed gap
    // reports fewer valid points, and an extreme lambda is flagged
    // instead of silently dominating the session mean.
    let bars = flow_bars(&trades, &quotes, 10_000);
    let lam = kyle_lambda_robust(&bars, 60);
    let lam_summary = lambda_tail_summary(&lam);
    write_csv(
        &format!("{out}/kyle.csv"),
        "time_ms,lambda,n_valid,tail_flag",
        &lam.iter()
            .filter_map(|w| {
                w.lambda
                    .map(|v| format!("{},{},{},{}", w.time_ms, v, w.n_valid, w.tail_flag as u8))
            })
            .collect::<Vec<_>>(),
    )?;

    // OFI bars with forward 30s mid returns (for the OFI-vs-return plot).
    // A forward return is NaN whenever any bar it spans was not
    // observed, so it never crosses a missing stretch; the observed
    // and segment columns let the dashboard apply the same mask.
    let ev = ofi_events(&quotes);
    let ob = ofi_bars(&quotes, &ev, 10_000)?;
    let t0 = ob[0].0;
    let status = toxicflow::metrics::bar_status(&quotes, 10_000);
    let observed: Vec<bool> = (0..ob.len())
        .map(|i| status.get(i).map(|b| b.observed).unwrap_or(false))
        .collect();
    let mids: Vec<f64> = ob.iter().map(|b| b.2).collect();
    let mut bar_segment = vec![0u32; ob.len()];
    for q in &quotes {
        let idx = ((q.time_ms - t0) / 10_000) as usize;
        if idx < bar_segment.len() {
            bar_segment[idx] = q.segment;
        }
    }
    // Missing bars report the segment they were carried from; the
    // observed flag, not the segment, is what masks their returns.
    for i in 1..bar_segment.len() {
        if !observed[i] {
            bar_segment[i] = bar_segment[i - 1];
        }
    }
    let mut signed = vec![0.0; ob.len()];
    for t in &trades {
        // A trade before the first OFI bar saturates into bucket 0.
        let idx = (t.time_ms.saturating_sub(t0) / 10_000) as usize;
        if idx < signed.len() {
            signed[idx] += t.signed_qty();
        }
    }
    write_csv(
        &format!("{out}/ofi.csv"),
        "time_ms,ofi,mid,spread,imbalance,signed_vol,fwd_ret_bps,observed,segment",
        &ob.iter()
            .enumerate()
            .map(|(i, b)| {
                let fwd = forward_return_bps(&mids, &observed, i, 3);
                format!(
                    "{},{:.4},{:.2},{:.4},{:+.4},{:.4},{},{},{}",
                    b.0, b.1, b.2, b.3, b.4, signed[i], fwd, observed[i] as u8, bar_segment[i]
                )
            })
            .collect::<Vec<_>>(),
    )?;

    // observational OFI-price response curve (same estimator as
    // the analyze section; the dashboard data gains a speed.csv
    // next to the other series and a speed block in the summary;
    // speed.csv keeps its v1 columns, the post-bar series is added
    // to the summary block)
    let speed_cfg = speed::SpeedConfig::default();
    let speed_res = speed::analyze_session_speed(dir, &quotes, &speed_cfg);
    if let Some(s) = &speed_res {
        write_csv(
            &format!("{out}/speed.csv"),
            "horizon_s,response_bps,ci_lo_bps,ci_hi_bps,n_origins",
            &s.horizons_s
                .iter()
                .zip(s.response_bps.iter())
                .zip(s.response_ci_bps.iter())
                .zip(s.n_origins.iter())
                .map(|(((h, r), ci), n)| format!("{h:.0},{r:.4},{:.4},{:.4},{n}", ci.0, ci.1))
                .collect::<Vec<_>>(),
        )?;
    }

    // prediction calibration
    let ds = predict::build_dataset(&quotes, &trades, 10_000, 3)?;
    let detail = predict::walk_forward_detailed(&ds, 4, 3);
    let rep = detail.as_ref().map(|d| &d.report);

    // P2: B3 (v3 frame) vs B5 (full v4 frame) on the same rows.
    let p2ds = predict::build_p2_dataset(&quotes, &trades, 10_000, 3);
    let p2_summary = match (
        predict::walk_forward_p2(&p2ds, predict::P2_B3_COLS, predict::P2Control::Off, 4, 3),
        predict::walk_forward_p2(&p2ds, predict::P2_B5_COLS, predict::P2Control::Off, 4, 3),
    ) {
        (Some(b3), Some(b5)) => Some((b3, b5)),
        _ => None,
    };

    // N4: persist the per-fold weights and the exact OOS probability
    // ledger under experiments/<run>/ next to the other exports, so
    // the evaluation can be reconstructed from disk alone.
    if let Some(detail) = &detail {
        let run = std::path::Path::new(dir)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "session".to_string());
        let created_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            // Current Unix time in ms is ~1.8e12, far below i64::MAX (~9.2e18);
            // saturate rather than truncate if it ever grew past the range.
            .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
            .unwrap_or(0);
        predict::write_prediction_ledger(
            &std::path::Path::new(out).join("experiments").join(run),
            detail,
            10_000,
            created_unix_ms,
        )?;
    }
    write_csv(
        &format!("{out}/calibration.csv"),
        "mean_pred,realized,n",
        &rep.as_ref()
            .map(|r| {
                r.calibration
                    .iter()
                    .map(|(mp, rl, n)| format!("{mp:.4},{rl:.4},{n}"))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default(),
    )?;

    // MM demo summary
    let cfg = strategy::MmConfig::default();
    let mm = strategy::run_mm(&quotes, &trades, &cfg);

    // P4 markout laboratory: per-trade rows with full timestamp
    // alignment go to markout.csv; the summary block joins
    // summary.json below.
    let lab = strategy::markout_lab(&quotes, &trades, &cfg, 30_000, 0.0);
    if let Some(lab) = &lab {
        write_csv(
            &format!("{out}/markout.csv"),
            "trade_time_ms,side,prior_quote_time_ms,prior_mid,prior_spread,later_quote_time_ms,later_mid,markout_bps",
            &lab.markout
                .rows
                .iter()
                .map(|r| {
                    let side = match r.side {
                        strategy::AggressorSide::Buy => "buy",
                        strategy::AggressorSide::Sell => "sell",
                    };
                    format!(
                        "{},{},{},{:.4},{:.4},{},{:.4},{:+.4}",
                        r.trade_time_ms,
                        side,
                        r.prior_quote_time_ms,
                        r.prior_mid,
                        r.prior_spread,
                        r.later_quote_time_ms,
                        r.later_mid,
                        r.markout_bps
                    )
                })
                .collect::<Vec<_>>(),
        )?;
    }

    let vp_vals: Vec<f64> = vp.iter().map(|(_, v)| *v).collect();
    let vp_mean = vp_vals.iter().sum::<f64>() / vp_vals.len() as f64;
    let lams: Vec<f64> = lam.iter().filter_map(|w| w.lambda).collect();
    let ofis: Vec<f64> = ob.iter().map(|b| b.1).collect();
    let ofi_m = ofis.iter().sum::<f64>() / ofis.len() as f64;
    let ofi_sd = (ofis.iter().map(|x| (x - ofi_m).powi(2)).sum::<f64>() / ofis.len() as f64).sqrt();
    let summary = serde_json::json!({
        "n_trades": trades.len(),
        "n_quotes": quotes.len(),
        "span_s": secs,
        "volume_btc": vol,
        "buy_share": buy_vol / vol,
        "price_lo": lo,
        "price_hi": hi,
        "vpin": {
            "n_buckets": bk.len(), "window": window,
            "mean": vp_mean,
            "p90": percentile(vp_vals.clone(), 0.9),
            "max": vp_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            "last": vp_vals.last().copied().unwrap_or(f64::NAN),
            "gate_threshold": cfg.vpin_threshold,
        },
        "kyle_lambda": {
            "mean": lams.iter().sum::<f64>() / lams.len().max(1) as f64,
            "last": lams.last().copied().unwrap_or(f64::NAN),
            "n_windows": lam_summary.n_windows,
            "n_with_lambda": lam_summary.n_with_lambda,
            "n_tail": lam_summary.n_tail,
            "tail_share": lam_summary.tail_share,
            "winsorized_mean": lam_summary.winsorized_mean_lambda,
            "median_abs_lambda": lam_summary.median_abs_lambda,
            "p99_abs_lambda": lam_summary.p99_abs_lambda,
        },
        "ofi": { "mean": ofi_m, "std": ofi_sd },
        "speed": speed_res.as_ref().map(|s| serde_json::json!({
            "bar_ms": s.bar_ms,
            "shock": "one standard deviation of per-bar OFI; an observational regressor measured from the same quote stream as the price, no news timestamps",
            "estimand": "observational OFI-price response (local projections, inclusive baseline)",
            "horizons_s": s.horizons_s,
            "response_bps": s.response_bps,
            "post_response_bps": s.post_response_bps,
            "fit_ok": s.fit_ok,
            "fit_failure": s.fit_failure,
            "r_inf_bps": s.r_inf_bps,
            "tau_s": s.tau_s,
            "tau_ci_s": s.tau_ci_s,
            "half_life_s": s.half_life_s,
            "half_life_ci_s": s.half_life_ci_s,
            "fit_r_squared": s.fit_r_squared,
        })).unwrap_or(serde_json::Value::Null),
        "gaps": {
            // N2 denominators: exact bar accounting on the 10 s grid.
            // Unobserved bars are carried-forward placeholders, never
            // fresh observations; dataset rows are post-censoring.
            "bar_ms": 10_000,
            "n_bars": ob.len(),
            "n_unobserved_bars": toxicflow::metrics::bar_status(&quotes, 10_000)
                .iter().filter(|s| !s.observed).count(),
            "n_dataset_rows": ds.len(),
        },
        "predict": rep.as_ref().map(|r| serde_json::json!({
            "feature_version": r.feature_version,
            "accuracy": r.accuracy, "accuracy_std": r.accuracy_std,
            "accuracy_std_rows": r.accuracy_std_rows,
            "accuracy_se_folds": r.accuracy_se_folds,
            "baseline": r.baseline, "n_bars": r.n_bars,
            "n_labeled": r.n_labeled, "n_oos": r.n_oos,
            "n_pos_oos": r.n_pos_oos, "n_neg_oos": r.n_neg_oos,
            "n_unscored": r.n_unscored,
            "n_folds": r.n_folds, "brier": r.brier,
            "log_loss": r.log_loss,
            "per_fold": r.per_fold,
        })).unwrap_or(serde_json::Value::Null),
        "p2": p2_summary.as_ref().map(|(b3, b5)| serde_json::json!({
            "feature_version": predict::P2_FEATURE_VERSION,
            "b3_accuracy": b3.accuracy, "b3_baseline": b3.baseline,
            "b3_brier": b3.brier, "b3_log_loss": b3.log_loss,
            "b5_accuracy": b5.accuracy, "b5_baseline": b5.baseline,
            "b5_brier": b5.brier, "b5_log_loss": b5.log_loss,
            "delta_accuracy": b5.accuracy - b3.accuracy,
            "n_labeled": b5.n_labeled, "n_oos": b5.n_oos,
        })).unwrap_or(serde_json::Value::Null),
        "mm": mm.as_ref().map(|r| serde_json::json!({
            "pnl_open": r.pnl_open, "pnl_gated": r.pnl_gated,
            "seconds": r.seconds, "seconds_gated": r.seconds_gated,
            "turnover": r.turnover, "inventory_end": r.inventory_end,
        })).unwrap_or(serde_json::Value::Null),
        "markout_lab": lab.as_ref().map(|lab| {
            let side = |s: &strategy::MarkoutSideSummary| serde_json::json!({
                "n_candidates": s.n_candidates, "n_no_prior": s.n_no_prior,
                "n_covered": s.n_covered, "coverage": s.coverage,
                "mean_markout": s.mean_markout, "ci_lo": s.ci_lo, "ci_hi": s.ci_hi,
                "mean_markout_bps": s.mean_markout_bps,
                "ci_lo_bps": s.ci_lo_bps, "ci_hi_bps": s.ci_hi_bps,
                "mean_spread": s.mean_spread,
            });
            let filter = |o: &strategy::FilterOutcome| serde_json::json!({
                "seconds_active": o.seconds_active, "seconds_gated": o.seconds_gated,
                "best_case_fill": o.best_case_fill, "worst_case_fill": o.worst_case_fill,
                "n_markout_trades": o.n_markout_trades,
                "mean_adverse_markout_bps": o.mean_adverse_markout_bps,
            });
            serde_json::json!({
                "horizon_ms": lab.markout.horizon_ms,
                "n_trades": lab.markout.n_trades,
                "n_no_prior": lab.markout.n_no_prior,
                "n_covered": lab.markout.n_covered,
                "coverage": lab.markout.coverage,
                "buy": side(&lab.markout.buy),
                "sell": side(&lab.markout.sell),
                "fill_bounds": {
                    "seconds_scored": lab.fill_bounds.seconds_scored,
                    "seconds_classified": lab.fill_bounds.seconds_classified,
                    "coverage": lab.fill_bounds.coverage,
                    "n_no_fill": lab.fill_bounds.n_no_fill,
                    "n_impossible": lab.fill_bounds.n_impossible,
                    "n_uncertain": lab.fill_bounds.n_uncertain,
                    "n_possible": lab.fill_bounds.n_possible,
                    "worst_case_fill": lab.fill_bounds.worst_case_fill,
                    "best_case_fill": lab.fill_bounds.best_case_fill,
                    "fill_claim_supported": lab.fill_bounds.fill_claim_supported,
                },
                "filters": {
                    "seconds_scored": lab.filters.seconds_scored,
                    "always_active": filter(&lab.filters.always_active),
                    "activity_only": filter(&lab.filters.activity_only),
                    "selective": filter(&lab.filters.selective),
                },
                "note": "Observable post-trade markouts and conservative fill bounds only; synthetic fills are not validation and no real-world maker strategy is observed.",
            })
        }).unwrap_or(serde_json::Value::Null),
    });
    std::fs::write(
        format!("{out}/summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!(
        "exported session -> {out} (vpin.csv, kyle.csv, ofi.csv, speed.csv, calibration.csv, markout.csv, summary.json)"
    );
    Ok(())
}

/// Per-bar signed flow and midprice change.
fn flow_bars(trades: &[Trade], quotes: &[Quote], bar_ms: i64) -> Vec<FlowBar> {
    if trades.is_empty() || quotes.is_empty() {
        return Vec::new();
    }
    let t0 = quotes[0].time_ms / bar_ms * bar_ms;
    let n = ((quotes.last().unwrap().time_ms - t0) / bar_ms + 1).max(1) as usize;
    let mut signed = vec![0.0; n];
    let mut mid = vec![f64::NAN; n];
    let mut obs = vec![false; n];
    for t in trades {
        let i = ((t.time_ms - t0) / bar_ms) as usize;
        if i < n {
            signed[i] += t.signed_qty();
        }
    }
    for q in quotes {
        let i = ((q.time_ms - t0) / bar_ms) as usize;
        if i < n {
            mid[i] = q.mid();
            obs[i] = true;
        }
    }
    let mut last = f64::NAN;
    let mut out = Vec::new();
    for i in 0..n {
        if mid[i].is_nan() {
            mid[i] = last;
        } else {
            last = mid[i];
        }
        if i > 0 && !mid[i].is_nan() && !mid[i - 1].is_nan() {
            out.push(FlowBar {
                time_ms: t0 + i as i64 * bar_ms,
                signed_vol: signed[i],
                dmid: mid[i] - mid[i - 1],
                // N2: flag carried bars and the first bar after a
                // hole, so rolling consumers can restart at the gap
                // instead of treating the outage as continuous time.
                gap_before: !obs[i] || !obs[i - 1],
            });
        }
    }
    out
}
/// Live terminal dashboard: rolling VPIN, touch imbalance, midprice.
/// Ctrl-C to stop.
async fn live_dashboard(symbol: &str) -> Result<(), Box<dyn Error>> {
    use toxicflow::booksync::{BookSync, DepthEvent, SnapshotData};

    let sym = symbol.to_lowercase();
    let url =
        format!("wss://data-stream.binance.vision/stream?streams={sym}@aggTrade/{sym}@depth@100ms");

    async fn snapshot(symbol: &str) -> Result<SnapshotData, Box<dyn Error>> {
        let url = format!(
            "https://data-api.binance.vision/api/v3/depth?symbol={}&limit=1000",
            symbol.to_uppercase()
        );
        let v: serde_json::Value = reqwest::get(&url).await?.json().await?;
        Ok(SnapshotData::from_json(&v)?)
    }

    let stream = toxicflow::net::tls_stream("data-stream.binance.vision").await?;
    let (ws, _) = tokio_tungstenite::client_async(&url, stream).await?;
    let (_, mut read) = ws.split();
    // The same sync state machine the recorder uses: events buffer
    // while unsynced, the snapshot merge is transactional, and a gap
    // drops the machine back to syncing with the event retained.
    let mut sync = BookSync::new();
    let mut fetch: Option<tokio::task::JoinHandle<Result<SnapshotData, String>>> = None;
    let mut trades: Vec<Trade> = Vec::new();
    // Persistent frozen-volume VPIN (Stage 3 H1): the estimator keeps
    // its buckets across display ticks, so the printed VPIN is a
    // cumulative rolling value comparable to the recorded-session
    // estimator instead of one tick's trades in isolation. Bucket
    // volume 1.0 BTC: on the recorded 3.25h session (749.6 BTC over
    // 11,724 s, about 0.064 BTC/s) a bucket fills in roughly 16 s and
    // the 20-bucket window spans about 5 minutes.
    let mut live_vpin = LiveVpin::new(1.0, 20);
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(2));
    println!("live {symbol}: persistent VPIN (1 BTC buckets / 20 window) + touch imbalance");
    loop {
        // Settle a finished snapshot fetch, and start one whenever the
        // machine is syncing with buffered events and no fetch is in
        // flight. A snapshot that turns out too old for the buffered
        // stream is therefore retried with a fresher one instead of
        // stalling unsynced.
        if let Some(h) = &fetch {
            if h.is_finished() {
                let h = fetch.take().unwrap();
                if let Ok(Ok(snap)) = h.await {
                    let mut quotes = Vec::new();
                    sync.merge_snapshot(&snap, &mut quotes);
                }
            }
        }
        if !sync.is_synced() && sync.buffered_len() > 0 && fetch.is_none() {
            let sym_owned = symbol.to_string();
            fetch = Some(tokio::spawn(async move {
                snapshot(&sym_owned).await.map_err(|e| e.to_string())
            }));
        }
        tokio::select! {
            _ = tick.tick() => {
                let book = sync.book();
                // Feed this tick's trades into the persistent estimator
                // and drop the buffer: the history now lives in the
                // estimator's completed buckets, so clearing the buffer
                // no longer discards it.
                live_vpin.feed(&trades);
                let v = live_vpin.vpin();
                let buckets = live_vpin.completed();
                let partial = live_vpin.partial_fill();
                let (imb, mid) = match book.touch() {
                    Some((bp, bq, ap, aq)) => {
                        let t = bq + aq;
                        ((bq - aq) / t.max(1e-12), (bp + ap) / 2.0)
                    }
                    None => (f64::NAN, f64::NAN),
                };
                let spread = book.spread().unwrap_or(f64::NAN);
                println!(
                    "mid {mid:>12.2}  spread {spread:>6.2}  vpin {v:.3}  imb {imb:+.3}  buckets {buckets} (+{partial:.2} BTC)"
                );
                trades.clear();
            }
            msg = read.next() => {
                let msg = match msg {
                    Some(Ok(m)) => m,
                    _ => break,
                };
                let Message::Text(txt) = msg else { continue };
                let v: serde_json::Value = match serde_json::from_str(&txt) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let d = &v["data"];
                match d["e"].as_str() {
                    // The recorder's strict parser, not a loose
                    // local one: a malformed trade is dropped with
                    // a diagnostic instead of entering the VPIN
                    // estimator as a zero, an epoch timestamp, a
                    // guessed aggressor side, or a non-finite
                    // quantity the bucket splitter cannot drain.
                    Some("aggTrade") => {
                        match toxicflow::recorder::parse_agg_trade(d) {
                            Ok(t) => trades.push(t),
                            Err(e) => {
                                eprintln!("live: dropping invalid aggTrade: {e}");
                            }
                        }
                    }
                    Some("depthUpdate") => {
                        match DepthEvent::from_json(d) {
                            Ok(ev) => {
                                sync.on_depth(ev);
                            }
                            Err(e) => {
                                eprintln!("live: dropping invalid depthUpdate: {e}");
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use toxicflow::metrics::{Quote, Trade};

    /// 20 minutes of synthetic quotes/trades: enough for all export series.
    fn synth_session() -> (Vec<Quote>, Vec<Trade>) {
        let mut quotes = Vec::new();
        let mut trades = Vec::new();
        let mut mid = 100.0;
        let mut s: u64 = 99;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as f64) / (u64::MAX as f64) - 0.5
        };
        for i in 0..1200 {
            let t = i as i64 * 1000;
            quotes.push(Quote {
                time_ms: t,
                bid_px: mid - 0.05,
                bid_sz: 5.0 + rnd().abs(),
                ask_px: mid + 0.05,
                ask_sz: 5.0 + rnd().abs(),
                segment: 0,
            });
            for k in 0..4 {
                trades.push(Trade {
                    time_ms: t + k * 200,
                    price: mid,
                    qty: 0.05,
                    is_buyer_maker: rnd() > 0.0,
                });
            }
            mid += rnd() * 0.02;
        }
        (quotes, trades)
    }

    #[test]
    fn export_writes_all_files() {
        let (quotes, trades) = synth_session();
        let tmp =
            std::env::temp_dir().join(format!("toxicflow_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        storage::write_trades(tmp.join("trades.parquet").to_str().unwrap(), &trades).unwrap();
        storage::write_quotes(tmp.join("quotes.parquet").to_str().unwrap(), &quotes).unwrap();
        let out = tmp.join("out");
        export_session(tmp.to_str().unwrap(), out.to_str().unwrap(), 50, 20, None)
            .expect("export failed");

        let vpin = std::fs::read_to_string(out.join("vpin.csv")).unwrap();
        assert!(vpin.starts_with("time_ms,vpin\n"));
        assert!(vpin.lines().count() > 2, "vpin.csv has no data rows");

        let kyle = std::fs::read_to_string(out.join("kyle.csv")).unwrap();
        assert!(kyle.starts_with("time_ms,lambda,n_valid,tail_flag\n"));
        assert!(kyle.lines().count() > 2, "kyle.csv has no data rows");

        let ofi = std::fs::read_to_string(out.join("ofi.csv")).unwrap();
        assert!(ofi.starts_with(
            "time_ms,ofi,mid,spread,imbalance,signed_vol,fwd_ret_bps,observed,segment\n"
        ));
        assert!(ofi.lines().count() > 40, "ofi.csv too short");

        let speed_csv = std::fs::read_to_string(out.join("speed.csv")).unwrap();
        assert!(speed_csv.starts_with("horizon_s,response_bps,ci_lo_bps,ci_hi_bps,n_origins\n"));
        assert!(
            speed_csv.lines().count() > 10,
            "speed.csv has too few horizons"
        );

        let cal = std::fs::read_to_string(out.join("calibration.csv")).unwrap();
        assert!(cal.starts_with("mean_pred,realized,n\n"));

        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("summary.json")).unwrap())
                .unwrap();
        assert_eq!(summary["n_trades"], trades.len() as u64);
        assert_eq!(summary["n_quotes"], quotes.len() as u64);
        assert!(summary["vpin"]["mean"].as_f64().unwrap() > 0.0);
        assert_eq!(summary["speed"]["bar_ms"], 1000);
        assert!(summary["speed"]["response_bps"].as_array().unwrap().len() > 10);
        assert!(summary["predict"]["accuracy"].as_f64().is_some());
        assert!(summary["mm"]["pnl_open"].as_f64().is_some());
        // P2: the export carries the B3 vs B5 normalized-flow block.
        assert_eq!(summary["p2"]["feature_version"], "v4");
        assert!(summary["p2"]["b3_accuracy"].as_f64().is_some());
        assert!(summary["p2"]["b5_accuracy"].as_f64().is_some());
        assert!(summary["p2"]["delta_accuracy"].as_f64().is_some());
        // E5: the export carries lambda tail diagnostics.
        assert!(summary["kyle_lambda"]["n_windows"].as_u64().is_some());
        assert!(summary["kyle_lambda"]["n_tail"].as_u64().is_some());
        assert!(summary["kyle_lambda"]["tail_share"].as_f64().is_some());
        assert!(summary["kyle_lambda"]["winsorized_mean"].as_f64().is_some());
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn n4_export_writes_prediction_ledger() {
        // Stage 3 N4: the export must persist the fold models and the
        // OOS probability ledger under experiments/<run>/, and the
        // independent loader must reconstruct them.
        let (quotes, trades) = synth_session();
        let tmp = std::env::temp_dir().join(format!("toxicflow_export_n4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        storage::write_trades(tmp.join("trades.parquet").to_str().unwrap(), &trades).unwrap();
        storage::write_quotes(tmp.join("quotes.parquet").to_str().unwrap(), &quotes).unwrap();
        let out = tmp.join("out");
        export_session(tmp.to_str().unwrap(), out.to_str().unwrap(), 50, 20, None)
            .expect("export failed");

        let exp_root = out.join("experiments");
        let runs: Vec<_> = std::fs::read_dir(&exp_root)
            .expect("experiments dir missing")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(runs.len(), 1, "expected exactly one experiment run dir");
        let run_dir = runs[0].path();
        let models = toxicflow::predict::load_fold_models(
            &std::fs::read_to_string(run_dir.join("fold_models.json")).unwrap(),
        )
        .expect("load fold models");
        let rows = toxicflow::predict::load_predictions(
            &std::fs::read_to_string(run_dir.join("predictions.csv")).unwrap(),
        )
        .expect("load predictions");
        assert!(!models.folds.is_empty(), "no fold records persisted");
        assert_eq!(models.past_in_memory_coefficients, "UNRECOVERABLE");
        let check = toxicflow::predict::verify_prediction_ledger(&models, &rows)
            .expect("ledger verification");
        assert_eq!(check.n_rows, models.n_oos);
        assert!(check.max_proba_err <= 1e-8);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn n2_flow_bars_flag_gap_bars() {
        // Quotes/trades on 1 s bars 0..=4, a 5-bar hole, then 10..=14.
        let mut quotes = Vec::new();
        let mut trades = Vec::new();
        for i in (0..=4).chain(10..=14) {
            let t = i as i64 * 1000;
            quotes.push(Quote {
                time_ms: t,
                bid_px: 100.0,
                bid_sz: 5.0,
                ask_px: 100.1,
                ask_sz: 5.0,
                segment: 0,
            });
            trades.push(Trade {
                time_ms: t + 10,
                price: 100.05,
                qty: 0.1,
                is_buyer_maker: false,
            });
        }
        let bars = flow_bars(&trades, &quotes, 1000);
        let flags: Vec<bool> = bars.iter().map(|b| b.gap_before).collect();
        // Emitted grid bars are 1..=14. Carried bars 5..=9 and the
        // first post-gap bar 10 are flagged; the rest are not.
        assert_eq!(bars.len(), 14);
        assert_eq!(
            flags,
            vec![
                false, false, false, false, // 1..=4
                true, true, true, true, true, // 5..=9 carried
                true, // 10 first post-gap
                false, false, false, false, // 11..=14
            ]
        );
    }

    #[test]
    fn audit_p2_4_forward_return_never_crosses_missing_bars() {
        // Bar 0 mid 100, bars 1-2 missing (carried mid), bar 3 mid
        // 101: the 3-bar forward return of bar 0 crosses the missing
        // stretch and must be absent, not +100 bps.
        let mids = [100.0, 100.0, 100.0, 101.0];
        let observed = [true, false, false, true];
        assert!(forward_return_bps(&mids, &observed, 0, 3).is_nan());
        // A missing endpoint or a missing origin is absent too.
        assert!(forward_return_bps(&mids, &[true, true, true, false], 0, 3).is_nan());
        assert!(forward_return_bps(&mids, &[false, true, true, true], 0, 3).is_nan());
        // Fully observed control: 100 to 101 over 3 bars is +100 bps.
        let fwd = forward_return_bps(&mids, &[true, true, true, true], 0, 3);
        assert!((fwd - 100.0).abs() < 1e-9, "fwd {fwd}");
        // Past the end of the grid there is no forward return.
        assert!(forward_return_bps(&mids, &[true; 4], 1, 3).is_nan());
    }

    #[test]
    fn export_rejects_empty_session() {
        let tmp =
            std::env::temp_dir().join(format!("toxicflow_export_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        storage::write_trades(tmp.join("trades.parquet").to_str().unwrap(), &[]).unwrap();
        storage::write_quotes(tmp.join("quotes.parquet").to_str().unwrap(), &[]).unwrap();
        let r = export_session(
            tmp.to_str().unwrap(),
            tmp.join("out").to_str().unwrap(),
            50,
            20,
            None,
        );
        assert!(r.is_err(), "empty session should fail");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn read_trades_rejects_wrong_schema_without_panicking() {
        use arrow::array::{Float64Array, Int64Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use std::sync::Arc;

        // Parquet file missing the "price" column: must be an Err, not a panic.
        let schema = Arc::new(Schema::new(vec![
            Field::new("time", DataType::Int64, false),
            Field::new("qty", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1i64, 2])),
                Arc::new(Float64Array::from(vec![0.5f64, 0.5])),
            ],
        )
        .unwrap();
        let tmp = std::env::temp_dir().join(format!("toxicflow_bad_schema_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("trades.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut w = ArrowWriter::try_new(file, schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();

        let r = storage::read_trades(path.to_str().unwrap());
        assert!(r.is_err(), "wrong-schema parquet should be an Err");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn percentile_clamps_out_of_range_p() {
        let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(xs.clone(), 0.0), 1.0);
        assert_eq!(percentile(xs.clone(), 1.0), 5.0);
        assert_eq!(percentile(xs.clone(), 1.5), 5.0);
        assert_eq!(percentile(xs.clone(), -0.5), 1.0);
    }

    fn try_cli(args: &[&str]) -> Result<Cli, clap::Error> {
        let mut argv = vec!["toxicflow"];
        argv.extend_from_slice(args);
        Cli::try_parse_from(argv)
    }

    #[test]
    fn record_minutes_must_be_positive_and_finite() {
        for bad in [
            "--minutes=-5",
            "--minutes=nan",
            "--minutes=inf",
            "--minutes=-inf",
            "--minutes=0",
        ] {
            assert!(
                try_cli(&["record", bad]).is_err(),
                "record {bad} must be rejected at parse time"
            );
        }
        assert!(try_cli(&["record", "--minutes=15"]).is_ok());
        assert!(try_cli(&["record"]).is_ok(), "defaults must parse");
    }

    #[test]
    fn analyze_export_bucket_params_must_be_positive() {
        for cmd in ["analyze", "export"] {
            for bad in [
                "--bucket-btc=nan",
                "--bucket-btc=inf",
                "--bucket-btc=-1",
                "--bucket-btc=0",
                "--buckets=0",
                "--window=0",
            ] {
                assert!(
                    try_cli(&[cmd, "session", bad]).is_err(),
                    "{cmd} {bad} must be rejected at parse time"
                );
            }
            assert!(
                try_cli(&[cmd, "session"]).is_ok(),
                "{cmd} defaults must parse"
            );
            assert!(try_cli(&[cmd, "session", "--bucket-btc=1.5"]).is_ok());
        }
    }

    #[test]
    fn monitor_params_must_be_in_range() {
        let base = ["monitor", "--journal=j.jsonl", "--fold-models=m.json"];
        for bad in [
            "--bar-ms=0",
            "--bar-ms=-1000",
            "--drift-margin=nan",
            "--drift-margin=inf",
            "--drift-margin=-0.1",
        ] {
            let mut args = base.to_vec();
            args.push(bad);
            assert!(
                try_cli(&args).is_err(),
                "monitor {bad} must be rejected at parse time"
            );
        }
        assert!(try_cli(&base).is_ok(), "monitor defaults must parse");
        let mut zero_margin = base.to_vec();
        zero_margin.push("--drift-margin=0");
        assert!(
            try_cli(&zero_margin).is_ok(),
            "a zero drift margin is a strict threshold and must parse"
        );
    }
}
