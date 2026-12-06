//! Model ladder: calibrated linear, compact nonlinear, sequences.
//!
//! Four rungs, in increasing complexity, evaluated on the P2 v4
//! feature frame under one purged walk-forward protocol (the same
//! fold geometry as `walk_forward_p2`: fold = n / (n_splits + 1),
//! purge gap = `horizon` bars):
//!
//! 1. `majority` — the training-only prior: every test row scores
//!    the positive rate of its fold's training rows. No features.
//! 2. `linear-calibrated` — L2 logistic regression on all 15 v4
//!    columns, with Platt calibration. The calibration map is fitted
//!    on the last 20% of each fold's training rows only, never on
//!    test rows; the logistic itself is fitted on the first 80%.
//! 3. `fm` — a compact nonlinear factorization machine: a linear
//!    term plus low-rank pairwise interactions (rank 4) over the 15
//!    v4 columns, trained by full-batch Adam from a fixed-seed init.
//!    Same Platt calibration protocol as the linear rung. A plain
//!    one-hidden-layer perceptron was tried for this rung first and
//!    dropped: on a pure pairwise-interaction signal its population
//!    gradient is zero at a symmetric init (every odd moment of the
//!    signal vanishes), so it sits at a saddle and learns nothing
//!    in any affordable number of steps, while the factorization
//!    machine's interaction gradients are first-order in the
//!    signal and learn it directly.
//! 4. `sequence` — a compact Elman RNN: hidden size 4, one tanh
//!    recurrent layer over a window of the last 5 bars' v3 features
//!    (OFI, OFI z-score, imbalance, spread z-score, signed volume),
//!    sigmoid read-out from the final hidden state, trained by
//!    full-batch Adam through time from a fixed-seed
//!    init. Same Platt calibration protocol. A row is scored only
//!    when its window is a run of consecutive bars (each step
//!    exactly `bar_ms` after the previous one); a window crossing a
//!    feed gap is skipped and counted as unscored for this rung.
//!
//! Selection (preregistered in `experiments/p6/grid.json`): the
//! simplest rung whose paired Brier difference against the best
//! rung is within one bootstrap standard error of zero, where the
//! difference is paired row by row on the held-out rows both rungs
//! scored and the standard error comes from its moving-block
//! bootstrap interval. Pairing matters: the rungs are scored on
//! the same rows, so the paired difference cancels the label noise
//! shared by both rungs and its interval is far tighter than the
//! interval of either absolute Brier score. A more complex rung is
//! selected only when it beats the simpler rungs by more than that
//! margin, so higher complexity is discarded when it is not better.
//! The selection is a report, not a promise: on data with no signal
//! it selects the majority rung.
//!
//! Every rung reports accuracy, Brier score, log loss, balanced
//! accuracy, a moving-block bootstrap interval for its Brier score,
//! paired Brier differences against the linear rung on the rows
//! both rungs scored, its parameter count, and its CPU cost (fit
//! plus predict wall time per fold). Ablations rerun the same
//! protocol with one change each: linear on the v3 columns only,
//! FM ranks 2 and 8, and a 3-bar sequence window.
//!
//! Nothing here reads a test outcome for fitting or selection:
//! standardization, calibration, and every fitted weight come from
//! training rows of the same fold only, and the selection rule is
//! fixed before any run. All fitting is deterministic: fixed seeds,
//! fixed iteration counts, no wall-clock input to any metric (timing
//! is recorded alongside the metrics, never inside them).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::predict::{
    block_bootstrap_mean_ci, P2Bar, ACCURACY_BLOCK_BARS, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED,
    FIT_L2, P2_N_FEATURES,
};

/// Schema tag for the ladder report.
pub const LADDER_SCHEMA: &str = "toxicflow.model-ladder/v1";

/// Grid schema tag for `experiments/p6/grid.json`.
pub const P6_GRID_SCHEMA: &str = "toxicflow.p6-grid/v1";

/// Fraction of each fold's training rows held out for Platt
/// calibration (the last fifth of the training rows, still strictly
/// before the test block). The base model fits on the rest.
pub const LADDER_CAL_FRACTION: f64 = 0.2;

/// FM rank of the main `fm` rung.
pub const LADDER_FM_RANK: usize = 4;

/// Sequence window (bars, including the decision bar) of the main
/// `sequence` rung.
pub const LADDER_SEQ_WINDOW: usize = 5;

/// Recurrent hidden size of the `sequence` rung.
pub const LADDER_SEQ_HIDDEN: usize = 4;

/// Full-batch Adam iterations for the FM rung.
pub const LADDER_FM_ITERS: usize = 600;
/// Adam learning rate for the FM rung.
pub const LADDER_FM_LR: f64 = 0.05;
/// L2 penalty for the FM rung (same units as `FIT_L2`). Set high
/// on purpose: with Adam the per-parameter step is normalized, so
/// a unit L2 penalty is normalized away and the interaction term
/// grows until the fitted logits are far more extreme than the
/// truth (fitted interaction 3.2 against a true 2.0 on the probe
/// fixture, test Brier 0.28). At 20 the fitted interaction lands
/// near 1.0 on the same probe and the walk-forward Brier improves
/// from 0.25 to about 0.21; at 100 the interaction is killed
/// outright. The value is preregistered in `experiments/p6/grid.json`.
pub const LADDER_FM_L2: f64 = 20.0;

/// Full-batch Adam iterations for the sequence rung.
pub const LADDER_SEQ_ITERS: usize = 600;
/// Adam learning rate for the sequence rung.
pub const LADDER_SEQ_LR: f64 = 0.02;
/// L2 penalty for the sequence rung.
pub const LADDER_SEQ_L2: f64 = 1.0;

/// Full-batch gradient-descent iterations for the linear rung.
pub const LADDER_LINEAR_ITERS: usize = 2000;
/// Learning rate for the linear rung.
pub const LADDER_LINEAR_LR: f64 = 0.5;

/// Gradient-descent iterations for Platt calibration.
pub const LADDER_PLATT_ITERS: usize = 200;
/// Learning rate for Platt calibration.
pub const LADDER_PLATT_LR: f64 = 0.1;
/// Prior strength for Platt calibration, on the total-loss scale:
/// the fitted map minimizes mean log loss plus
/// `(LADDER_PLATT_PRIOR / n) * ((a - 1)^2 + b^2)` over the `n`
/// calibration rows, pulling it toward the identity map. On a small
/// calibration set (tens of rows) the unregularized map chases the
/// set's own positive-rate noise — on the probe fixture it learned
/// an intercept shift of -0.32 from a 77-row slice and made test
/// Brier worse by 0.014 — while the prior keeps the map near
/// identity unless the data strongly disagree. Dividing by `n` keeps
/// the prior negligible on large calibration sets, where the data
/// speak for themselves. Preregistered in `experiments/p6/grid.json`.
pub const LADDER_PLATT_PRIOR: f64 = 4.0;

/// Seed for the FM embedding init (xorshift).
pub const LADDER_FM_SEED: u64 = 0x5EED_1A8B_3C4D_5E6F;
/// Seed for the sequence weight init (xorshift).
pub const LADDER_SEQ_SEED: u64 = 0x5EED_2B9C_4D5E_6F70;
/// Seed for the Brier bootstrap intervals (the shared TF6 seed,
/// xored per rung so the resamples differ between rungs).
pub const LADDER_BOOTSTRAP_SEED: u64 = BOOTSTRAP_SEED;

// ---- deterministic RNG -------------------------------------------

/// Fixed-seed xorshift64, the same construction the P2 permutation
/// control uses. Deterministic, no randomness at run time.
struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut s = self.0 | 1;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }

    /// Uniform in [-range, range].
    fn uniform(&mut self, range: f64) -> f64 {
        (self.next_u64() as f64 / u64::MAX as f64) * 2.0 * range - range
    }
}

/// Full-batch Adam state for one parameter block: first- and
/// second-moment estimates with bias correction. Deterministic:
/// the state starts at zero and the update is a pure function of
/// the gradients seen.
struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl AdamState {
    fn new(n: usize) -> AdamState {
        AdamState {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, x: &mut [f64], g: &[f64], lr: f64) {
        self.t += 1;
        let t = self.t as f64;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        for i in 0..x.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            x[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
}

// ---- standardization ----------------------------------------------

/// Per-column mean / population sd learned from fit rows only.
/// The sd floor mirrors the logistic fitter in `predict.rs`.
#[derive(Debug, Clone)]
struct Standardizer {
    mu: Vec<f64>,
    sd: Vec<f64>,
}

impl Standardizer {
    fn fit(rows: &[Vec<f64>]) -> Standardizer {
        let n = rows.len().max(1) as f64;
        let d = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut mu = vec![0.0; d];
        for row in rows {
            for j in 0..d {
                mu[j] += row[j];
            }
        }
        for m in mu.iter_mut() {
            *m /= n;
        }
        let mut sd = vec![0.0; d];
        for row in rows {
            for j in 0..d {
                let z = row[j] - mu[j];
                sd[j] += z * z;
            }
        }
        for s in sd.iter_mut() {
            *s = (*s / n).sqrt() + 1e-12;
        }
        Standardizer { mu, sd }
    }

    fn apply(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .enumerate()
            .map(|(j, &x)| (x - self.mu[j]) / self.sd[j])
            .collect()
    }
}

// ---- Platt calibration ---------------------------------------------

/// A Platt map p = sigmoid(a * z + b) over a base model's logit z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Platt {
    pub a: f64,
    pub b: f64,
}

impl Platt {
    /// Identity map: no calibration.
    pub const IDENTITY: Platt = Platt { a: 1.0, b: 0.0 };

    pub fn apply(&self, p: f64) -> f64 {
        sigmoid(self.a * logit(p) + self.b)
    }
}

/// Fit a Platt map by gradient descent on the mean log loss of the
/// calibration pairs (base logit, label), plus a prior pulling the
/// map toward identity (see `LADDER_PLATT_PRIOR`). Returns the
/// identity map when the calibration set is too small or
/// single-class, so a degenerate split calibrates nothing instead
/// of inventing a map.
pub fn fit_platt(logits: &[f64], labels: &[u8]) -> Platt {
    let n = logits.len();
    if n < 10 {
        return Platt::IDENTITY;
    }
    let n_pos: usize = labels.iter().map(|&y| usize::from(y)).sum();
    if n_pos == 0 || n_pos == n {
        return Platt::IDENTITY;
    }
    let mut a = 1.0f64;
    let mut b = 0.0f64;
    for _ in 0..LADDER_PLATT_ITERS {
        let mut ga = 0.0f64;
        let mut gb = 0.0f64;
        for (&z, &y) in logits.iter().zip(labels.iter()) {
            let err = sigmoid(a * z + b) - y as f64;
            ga += err * z;
            gb += err;
        }
        ga = ga / n as f64 + 2.0 * (LADDER_PLATT_PRIOR / n as f64) * (a - 1.0);
        gb = gb / n as f64 + 2.0 * (LADDER_PLATT_PRIOR / n as f64) * b;
        a -= LADDER_PLATT_LR * ga;
        b -= LADDER_PLATT_LR * gb;
    }
    Platt { a, b }
}

// ---- linear rung -----------------------------------------------------

/// Full-batch gradient descent for L2 logistic regression on
/// standardized rows. Returns weights with the intercept last.
/// Mirrors `fit_logistic` in `predict.rs`, but works on the
/// standardized rows directly (the caller owns standardization).
fn fit_logistic_std(xs: &[Vec<f64>], y: &[u8], l2: f64, iters: usize, lr: f64) -> Vec<f64> {
    let n = xs.len() as f64;
    let d = xs.first().map(|r| r.len()).unwrap_or(0);
    let mut w = vec![0.0; d + 1];
    for _ in 0..iters {
        let mut grad = vec![0.0; d + 1];
        for (row, &yi) in xs.iter().zip(y.iter()) {
            let mut z = w[d];
            for j in 0..d {
                z += w[j] * row[j];
            }
            let err = sigmoid(z) - yi as f64;
            for j in 0..d {
                grad[j] += err * row[j];
            }
            grad[d] += err;
        }
        for j in 0..d {
            w[j] -= lr * (grad[j] / n + l2 * w[j] / n);
        }
        w[d] -= lr * grad[d] / n;
    }
    w
}

fn logistic_proba_std(x: &[f64], w: &[f64]) -> f64 {
    let d = x.len();
    let mut z = w[d];
    for j in 0..d {
        z += w[j] * x[j];
    }
    sigmoid(z)
}

// ---- FM rung ---------------------------------------------------------

/// A factorization machine of rank `k` over `d` standardized
/// features: a linear term plus low-rank pairwise interactions,
/// z = b + sum_j w_j x_j + sum_{j<l} <v_j, v_l> x_j x_l, with a
/// sigmoid read-out. The interaction sum is computed with the
/// standard identity sum_{j<l} <v_j,v_l> x_j x_l =
/// 0.5 * sum_f ((sum_j v_{j,f} x_j)^2 - sum_j v_{j,f}^2 x_j^2),
/// so a forward pass costs O(d*k), not O(d^2*k). Linear weights
/// start at zero and embeddings at small fixed-seed values; unlike
/// a perceptron, the interaction gradient here is first-order in
/// the signal (dL/dv_{j,f} = err * x_j * (s_f - v_{j,f} x_j)),
/// so a pairwise signal is learnable from the first step.
#[derive(Debug, Clone)]
struct Fm {
    d: usize,
    k: usize,
    w: Vec<f64>,
    b: f64,
    v: Vec<f64>,
}

impl Fm {
    fn init(d: usize, k: usize, seed: u64) -> Fm {
        let mut rng = XorShift(seed);
        Fm {
            d,
            k,
            w: vec![0.0; d],
            b: 0.0,
            v: (0..d * k).map(|_| rng.uniform(0.1)).collect(),
        }
    }

    /// Forward pass: the logit z (the sigmoid is applied by the
    /// caller when a probability is needed).
    fn logit(&self, x: &[f64]) -> f64 {
        let mut z = self.b;
        for j in 0..self.d {
            z += self.w[j] * x[j];
        }
        for f in 0..self.k {
            let mut s = 0.0;
            let mut sq = 0.0;
            for j in 0..self.d {
                let vjf = self.v[j * self.k + f];
                s += vjf * x[j];
                sq += vjf * vjf * x[j] * x[j];
            }
            z += 0.5 * (s * s - sq);
        }
        z
    }

    fn proba(&self, x: &[f64]) -> f64 {
        sigmoid(self.logit(x))
    }

    /// Full-batch Adam on the mean log loss with L2 on the weights
    /// and embeddings (not the intercept).
    fn fit(&mut self, xs: &[Vec<f64>], y: &[u8], l2: f64, iters: usize, lr: f64) {
        let n = xs.len() as f64;
        let mut a_w = AdamState::new(self.d);
        let mut a_b = AdamState::new(1);
        let mut a_v = AdamState::new(self.d * self.k);
        for _ in 0..iters {
            let mut gw = vec![0.0; self.d];
            let mut gb = 0.0f64;
            let mut gv = vec![0.0; self.d * self.k];
            for (x, &yi) in xs.iter().zip(y.iter()) {
                let p = self.proba(x);
                let err = p - yi as f64;
                // Per-factor pooled sums s_f, needed by every
                // embedding gradient for this row.
                let mut s = vec![0.0; self.k];
                for f in 0..self.k {
                    for j in 0..self.d {
                        s[f] += self.v[j * self.k + f] * x[j];
                    }
                }
                for (j, &xj) in x.iter().enumerate() {
                    gw[j] += err * xj;
                    for (f, &sf) in s.iter().enumerate() {
                        let idx = j * self.k + f;
                        gv[idx] += err * xj * (sf - self.v[idx] * xj);
                    }
                }
                gb += err;
            }
            for j in 0..self.d {
                gw[j] = gw[j] / n + l2 * self.w[j] / n;
            }
            for idx in 0..self.d * self.k {
                gv[idx] = gv[idx] / n + l2 * self.v[idx] / n;
            }
            gb /= n;
            a_w.step(&mut self.w, &gw, lr);
            a_b.step(std::slice::from_mut(&mut self.b), &[gb], lr);
            a_v.step(&mut self.v, &gv, lr);
        }
    }
}

// ---- sequence rung ---------------------------------------------------

/// A compact Elman RNN: one tanh recurrent layer of `hidden` units
/// over the last `window` bars' v3 features, sigmoid read-out from
/// the final hidden state. Weights: W_in (hidden x 5), W_h
/// (hidden x hidden), b_h (hidden), W_out (hidden), b_out.
#[derive(Debug, Clone)]
struct SeqRnn {
    hidden: usize,
    w_in: Vec<f64>,
    w_h: Vec<f64>,
    b_h: Vec<f64>,
    w_out: Vec<f64>,
    b_out: f64,
}

impl SeqRnn {
    fn init(hidden: usize, seed: u64) -> SeqRnn {
        let mut rng = XorShift(seed);
        let r_in = 1.0 / (5.0f64).sqrt();
        let r_h = 1.0 / (hidden as f64).sqrt();
        SeqRnn {
            hidden,
            w_in: (0..hidden * 5).map(|_| rng.uniform(r_in)).collect(),
            w_h: (0..hidden * hidden).map(|_| rng.uniform(r_h)).collect(),
            b_h: vec![0.0; hidden],
            w_out: (0..hidden).map(|_| rng.uniform(r_h)).collect(),
            b_out: 0.0,
        }
    }

    /// Forward pass over a window of standardized v3 rows, oldest
    /// first. Returns the hidden states (one per step) and the
    /// output probability.
    fn forward(&self, window: &[Vec<f64>]) -> (Vec<Vec<f64>>, f64) {
        let mut states: Vec<Vec<f64>> = Vec::with_capacity(window.len());
        let mut h_prev = vec![0.0; self.hidden];
        for x in window {
            let mut h = vec![0.0; self.hidden];
            for i in 0..self.hidden {
                let mut s = self.b_h[i];
                for j in 0..5 {
                    s += self.w_in[i * 5 + j] * x[j];
                }
                for k in 0..self.hidden {
                    s += self.w_h[i * self.hidden + k] * h_prev[k];
                }
                h[i] = s.tanh();
            }
            states.push(h.clone());
            h_prev = h;
        }
        let h_last = states
            .last()
            .cloned()
            .unwrap_or_else(|| vec![0.0; self.hidden]);
        let mut z = self.b_out;
        for i in 0..self.hidden {
            z += self.w_out[i] * h_last[i];
        }
        (states, sigmoid(z))
    }

    fn proba(&self, window: &[Vec<f64>]) -> f64 {
        self.forward(window).1
    }

    /// Full-batch Adam through time on the mean log loss with L2
    /// on the weights (not the biases).
    fn fit(&mut self, windows: &[Vec<Vec<f64>>], y: &[u8], l2: f64, iters: usize, lr: f64) {
        let n = windows.len() as f64;
        let h = self.hidden;
        let mut a_w_in = AdamState::new(h * 5);
        let mut a_w_h = AdamState::new(h * h);
        let mut a_b_h = AdamState::new(h);
        let mut a_w_out = AdamState::new(h);
        let mut a_b_out = AdamState::new(1);
        for _ in 0..iters {
            let mut gw_in = vec![0.0; h * 5];
            let mut gw_h = vec![0.0; h * h];
            let mut gb_h = vec![0.0; h];
            let mut gw_out = vec![0.0; h];
            let mut gb_out = 0.0f64;
            for (window, &yi) in windows.iter().zip(y.iter()) {
                let (states, p) = self.forward(window);
                let err = p - yi as f64;
                // Output layer.
                let h_last = &states[states.len() - 1];
                for i in 0..h {
                    gw_out[i] += err * h_last[i];
                }
                gb_out += err;
                // Backprop through time: dh[t] holds dL/dh_t.
                let mut dh: Vec<f64> = (0..h).map(|i| err * self.w_out[i]).collect();
                for t in (0..window.len()).rev() {
                    let ht = &states[t];
                    let h_prev: &[f64] = if t == 0 { &[] } else { &states[t - 1] };
                    // dL/dpre_t = dh[t] * tanh'(pre_t).
                    let mut dpre = vec![0.0; h];
                    for i in 0..h {
                        dpre[i] = dh[i] * (1.0 - ht[i] * ht[i]);
                    }
                    for i in 0..h {
                        for j in 0..5 {
                            gw_in[i * 5 + j] += dpre[i] * window[t][j];
                        }
                        if t > 0 {
                            for k in 0..h {
                                gw_h[i * h + k] += dpre[i] * h_prev[k];
                            }
                        }
                        gb_h[i] += dpre[i];
                    }
                    // Propagate to the previous step.
                    if t > 0 {
                        let mut dh_prev = vec![0.0; h];
                        for k in 0..h {
                            let mut s = 0.0;
                            for i in 0..h {
                                s += self.w_h[i * h + k] * dpre[i];
                            }
                            dh_prev[k] = s;
                        }
                        dh = dh_prev;
                    }
                }
            }
            for i in 0..h {
                for j in 0..5 {
                    let k = i * 5 + j;
                    gw_in[k] = gw_in[k] / n + l2 * self.w_in[k] / n;
                }
                for k in 0..h {
                    let idx = i * h + k;
                    gw_h[idx] = gw_h[idx] / n + l2 * self.w_h[idx] / n;
                }
                gb_h[i] /= n;
                gw_out[i] = gw_out[i] / n + l2 * self.w_out[i] / n;
            }
            gb_out /= n;
            a_w_in.step(&mut self.w_in, &gw_in, lr);
            a_w_h.step(&mut self.w_h, &gw_h, lr);
            a_b_h.step(&mut self.b_h, &gb_h, lr);
            a_w_out.step(&mut self.w_out, &gw_out, lr);
            a_b_out.step(std::slice::from_mut(&mut self.b_out), &[gb_out], lr);
        }
    }
}

// ---- ladder specification --------------------------------------------

/// One rung of the ladder, in increasing complexity order. The order
/// is the selection order: on a tie the earlier rung wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LadderRung {
    Majority,
    Linear,
    Fm,
    Sequence,
}

impl LadderRung {
    /// Stable id used in reports and the grid file.
    pub fn id(&self) -> &'static str {
        match self {
            LadderRung::Majority => "majority",
            LadderRung::Linear => "linear-calibrated",
            LadderRung::Fm => "fm",
            LadderRung::Sequence => "sequence",
        }
    }

    /// Complexity rank: 0 is simplest. Selection walks this order.
    pub fn rank(&self) -> usize {
        match self {
            LadderRung::Majority => 0,
            LadderRung::Linear => 1,
            LadderRung::Fm => 2,
            LadderRung::Sequence => 3,
        }
    }
}

/// One evaluated variant: a main rung or an ablation of one.
/// `cols` selects the v4 columns a per-row model sees; `hidden` is
/// the FM rank or the RNN hidden size; `window` is the sequence
/// window in bars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantSpec {
    pub id: String,
    pub rung: LadderRung,
    pub cols: Vec<usize>,
    pub hidden: usize,
    pub window: usize,
}

impl VariantSpec {
    /// Parameter count of the fitted model, including the two Platt
    /// parameters for every rung that is calibrated. The majority
    /// rung has one parameter: the training positive rate.
    pub fn n_params(&self) -> usize {
        match self.rung {
            LadderRung::Majority => 1,
            LadderRung::Linear => self.cols.len() + 1 + 2,
            LadderRung::Fm => self.cols.len() + 1 + self.cols.len() * self.hidden + 2,
            LadderRung::Sequence => {
                self.hidden * 5 + self.hidden * self.hidden + self.hidden + self.hidden + 1 + 2
            }
        }
    }
}

/// The four main rungs, in selection order.
pub fn main_rungs() -> Vec<VariantSpec> {
    vec![
        VariantSpec {
            id: "majority".to_string(),
            rung: LadderRung::Majority,
            cols: vec![],
            hidden: 0,
            window: 0,
        },
        VariantSpec {
            id: "linear-calibrated".to_string(),
            rung: LadderRung::Linear,
            cols: (0..P2_N_FEATURES).collect(),
            hidden: 0,
            window: 0,
        },
        VariantSpec {
            id: "fm".to_string(),
            rung: LadderRung::Fm,
            cols: (0..P2_N_FEATURES).collect(),
            hidden: LADDER_FM_RANK,
            window: 0,
        },
        VariantSpec {
            id: "sequence".to_string(),
            rung: LadderRung::Sequence,
            cols: (0..5).collect(),
            hidden: LADDER_SEQ_HIDDEN,
            window: LADDER_SEQ_WINDOW,
        },
    ]
}

/// The ablation variants: each changes exactly one thing from its
/// parent rung and reruns the full protocol.
pub fn ablation_variants() -> Vec<VariantSpec> {
    vec![
        VariantSpec {
            id: "linear-v3".to_string(),
            rung: LadderRung::Linear,
            cols: (0..5).collect(),
            hidden: 0,
            window: 0,
        },
        VariantSpec {
            id: "fm-k2".to_string(),
            rung: LadderRung::Fm,
            cols: (0..P2_N_FEATURES).collect(),
            hidden: 2,
            window: 0,
        },
        VariantSpec {
            id: "fm-k8".to_string(),
            rung: LadderRung::Fm,
            cols: (0..P2_N_FEATURES).collect(),
            hidden: 8,
            window: 0,
        },
        VariantSpec {
            id: "sequence-w3".to_string(),
            rung: LadderRung::Sequence,
            cols: (0..5).collect(),
            hidden: LADDER_SEQ_HIDDEN,
            window: 3,
        },
    ]
}

// ---- preregistered grid ----------------------------------------------

/// One frozen P6 grid cell: a variant plus its kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct P6Config {
    pub id: String,
    pub kind: String,
    pub rung: LadderRung,
    pub cols: Vec<usize>,
    pub hidden: usize,
    pub window: usize,
}

impl P6Config {
    pub fn variant(&self) -> VariantSpec {
        VariantSpec {
            id: self.id.clone(),
            rung: self.rung,
            cols: self.cols.clone(),
            hidden: self.hidden,
            window: self.window,
        }
    }
}

fn p6_cfg(id: &str, kind: &str, spec: &VariantSpec) -> P6Config {
    P6Config {
        id: id.to_string(),
        kind: kind.to_string(),
        rung: spec.rung,
        cols: spec.cols.clone(),
        hidden: spec.hidden,
        window: spec.window,
    }
}

/// The frozen P6 grid, in grid-file order: the four main rungs,
/// then the four ablations.
pub fn preregistered_p6_grid() -> Vec<P6Config> {
    let mut grid = Vec::with_capacity(8);
    for spec in main_rungs() {
        grid.push(p6_cfg(&spec.id.clone(), "rung", &spec));
    }
    for spec in ablation_variants() {
        grid.push(p6_cfg(&spec.id.clone(), "ablation", &spec));
    }
    grid
}

/// Parse the `configs` array of a P6 grid file
/// (`experiments/p6/grid.json`). Each entry carries `id`, `kind`,
/// `rung`, `cols`, `hidden` and `window`; entry order is preserved.
pub fn p6_grid_from_json(text: &str) -> Result<Vec<P6Config>, String> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("p6 grid.json does not parse: {e}"))?;
    let configs = v
        .get("configs")
        .and_then(|c| c.as_array())
        .ok_or("p6 grid.json has no configs array")?;
    let mut out = Vec::with_capacity(configs.len());
    for (i, c) in configs.iter().enumerate() {
        let get_str = |k: &str| {
            c.get(k)
                .and_then(|v| v.as_str())
                .ok_or(format!("p6 grid config {i} has no {k}"))
        };
        let id = get_str("id")?.to_string();
        let kind = get_str("kind")?.to_string();
        let rung = match get_str("rung")? {
            "majority" => LadderRung::Majority,
            "linear-calibrated" => LadderRung::Linear,
            "fm" => LadderRung::Fm,
            "sequence" => LadderRung::Sequence,
            other => return Err(format!("p6 grid config {i} has unknown rung {other}")),
        };
        let cols = c
            .get("cols")
            .and_then(|v| v.as_array())
            .ok_or(format!("p6 grid config {i} has no cols"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|n| n as usize)
                    .ok_or(format!("p6 grid config {i} has a non-integer col"))
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let hidden = c
            .get("hidden")
            .and_then(|v| v.as_u64())
            .ok_or(format!("p6 grid config {i} has no hidden"))? as usize;
        let window = c
            .get("window")
            .and_then(|v| v.as_u64())
            .ok_or(format!("p6 grid config {i} has no window"))? as usize;
        out.push(P6Config {
            id,
            kind,
            rung,
            cols,
            hidden,
            window,
        });
    }
    Ok(out)
}

// ---- evaluation ------------------------------------------------------

/// One scored out-of-sample row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderPrediction {
    pub fold: usize,
    pub row: usize,
    pub time_ms: i64,
    pub target: u8,
    pub proba: f64,
}

/// One fold's scores for one variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderFoldMetrics {
    pub fold: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub n_scored: usize,
    pub accuracy: f64,
    pub brier: f64,
    pub log_loss: f64,
    /// Wall time fitting this fold's model, milliseconds.
    pub fit_ms: f64,
    /// Wall time scoring this fold's test rows, milliseconds.
    pub predict_ms: f64,
}

/// A full walk-forward evaluation of one variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RungEval {
    pub id: String,
    pub rung: LadderRung,
    /// Fitted parameter count, including Platt parameters where
    /// the rung is calibrated.
    pub n_params: usize,
    /// Labeled rows fed to the evaluation.
    pub n_labeled: usize,
    /// Held-out predictions scored: the exact denominator behind
    /// accuracy, Brier score and log loss.
    pub n_oos: usize,
    pub n_pos_oos: usize,
    pub n_neg_oos: usize,
    /// Labeled rows never scored by this rung: training rows,
    /// purge-gap rows, and (sequence rung only) rows whose window
    /// is not a run of consecutive bars.
    pub n_unscored: usize,
    pub accuracy: f64,
    /// Out-of-sample accuracy of the training-majority predictor on
    /// the same scored rows (the majority rung's accuracy).
    pub baseline: f64,
    pub brier: f64,
    /// Moving-block bootstrap 95% interval for the Brier score.
    pub brier_ci: (f64, f64),
    pub log_loss: f64,
    pub balanced_accuracy: f64,
    /// Paired Brier difference against the linear rung on the rows
    /// both rungs scored (this rung minus linear; negative means
    /// this rung scores better), with its block-bootstrap interval.
    /// Empty for the linear rung itself.
    pub paired_brier_vs_linear: Option<(f64, (f64, f64))>,
    /// Paired Brier difference against the best rung (lowest Brier
    /// among the main rungs) on the rows both scored, with its
    /// block-bootstrap interval. This is the selection statistic:
    /// the simplest rung whose difference is within one standard
    /// error of zero is selected. Empty for the best rung itself.
    pub paired_brier_vs_best: Option<(f64, (f64, f64))>,
    /// Total fit + predict wall time over all folds, milliseconds.
    pub fit_ms: f64,
    pub predict_ms: f64,
    pub per_fold: Vec<LadderFoldMetrics>,
    pub predictions: Vec<LadderPrediction>,
}

/// One ablation result: the variant id, its headline proper scores,
/// and its cost, all from a full walk-forward evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationEval {
    pub id: String,
    pub rung: LadderRung,
    pub n_params: usize,
    pub n_oos: usize,
    pub accuracy: f64,
    pub brier: f64,
    pub log_loss: f64,
    pub fit_ms: f64,
    pub predict_ms: f64,
}

/// The ladder report: every main rung, the selection, and the
/// ablations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderEval {
    pub schema: String,
    pub n_labeled: usize,
    pub n_splits: usize,
    pub horizon_bars: usize,
    pub bar_ms: i64,
    pub rungs: Vec<RungEval>,
    /// Id of the selected rung under the preregistered rule.
    pub selected: String,
    /// Best (lowest) Brier score among the main rungs.
    pub best_brier: f64,
    /// One bootstrap standard error of the best rung's Brier score
    /// (descriptive uncertainty, not the selection statistic: the
    /// selection uses the paired differences in
    /// `RungEval::paired_brier_vs_best`).
    pub best_brier_se: f64,
    pub ablations: Vec<AblationEval>,
}

fn clamp01(p: f64) -> f64 {
    p.clamp(0.0, 1.0)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn score_rows(preds: &[(u8, f64)]) -> (f64, f64, f64, f64) {
    // Returns (accuracy, brier, log_loss, balanced_accuracy).
    let n = preds.len() as f64;
    let acc = preds
        .iter()
        .map(|(y, p)| f64::from(u8::from(*p > 0.5) == *y))
        .sum::<f64>()
        / n;
    let brier = preds
        .iter()
        .map(|(y, p)| (p - f64::from(*y)).powi(2))
        .sum::<f64>()
        / n;
    let ll = preds
        .iter()
        .map(|(y, p)| {
            let pc = p.clamp(1e-15, 1.0 - 1e-15);
            if *y == 1 {
                -pc.ln()
            } else {
                -(1.0 - pc).ln()
            }
        })
        .sum::<f64>()
        / n;
    let (mut tp, mut fn_, mut tn, mut fp) = (0usize, 0usize, 0usize, 0usize);
    for (y, p) in preds {
        match (*y, *p > 0.5) {
            (1, true) => tp += 1,
            (1, false) => fn_ += 1,
            (0, false) => tn += 1,
            (0, true) => fp += 1,
            _ => unreachable!(),
        }
    }
    let bal = if tp + fn_ == 0 || tn + fp == 0 {
        f64::NAN
    } else {
        0.5 * (tp as f64 / (tp + fn_) as f64 + tn as f64 / (tn + fp) as f64)
    };
    (acc, brier, ll, bal)
}

/// Standard error implied by a 95% bootstrap interval.
fn ci_to_se(ci: (f64, f64)) -> f64 {
    (ci.1 - ci.0) / (2.0 * 1.96)
}

/// A sequence window is valid only when its rows are a run of
/// consecutive bars: each step exactly `bar_ms` after the previous
/// one. A window crossing a feed gap is never scored.
fn window_valid(bars: &[P2Bar], end: usize, window: usize, bar_ms: i64) -> bool {
    if window == 0 || end + 1 < window {
        return false;
    }
    let start = end + 1 - window;
    for i in start + 1..=end {
        if bars[i].time_ms - bars[i - 1].time_ms != bar_ms {
            return false;
        }
    }
    true
}

/// Purged walk-forward evaluation of one variant, with the same
/// fold geometry as `walk_forward_p2`. Returns `None` on thin data
/// (fewer than 60 rows, or a fold smaller than 10 rows) or when no
/// test row is scored. `baseline` is left NaN and
/// `paired_brier_vs_linear` left `None`: `evaluate_ladder` fills
/// them in from the majority and linear rungs once all rungs are
/// evaluated on the same rows.
pub fn eval_variant(
    bars: &[P2Bar],
    bar_ms: i64,
    n_splits: usize,
    horizon: usize,
    spec: &VariantSpec,
) -> Option<RungEval> {
    let n = bars.len();
    if n < 60 {
        return None;
    }
    let fold = n / (n_splits + 1);
    if fold < 10 {
        return None;
    }
    let mut per_fold: Vec<LadderFoldMetrics> = Vec::new();
    let mut predictions: Vec<LadderPrediction> = Vec::new();
    let mut total_fit_ms = 0.0f64;
    let mut total_predict_ms = 0.0f64;
    for k in 1..=n_splits {
        let a = k * fold;
        let b = ((k + 1) * fold).min(n);
        let train_end = a.saturating_sub(horizon);
        if train_end < 30 || b - a < 10 {
            continue;
        }
        let fold_idx = per_fold.len();
        let train = &bars[..train_end];
        // Calibration split: the base model fits on the first 80%
        // of the training rows; Platt calibration fits on the last
        // 20%. Both parts sit strictly before the test block.
        let n_fit = train_end * 4 / 5;
        let fit_rows = &bars[..n_fit];
        let cal_rows = &bars[n_fit..train_end];

        let fit_start = Instant::now();
        // A closure that scores one global row index, or None when
        // the row cannot be scored (sequence window only).
        let mut scorer: Box<dyn FnMut(usize) -> Option<f64>> = match spec.rung {
            LadderRung::Majority => {
                let pos = train.iter().filter(|r| r.target == 1).count();
                let p = (pos as f64 / train.len() as f64).clamp(1e-6, 1.0 - 1e-6);
                Box::new(move |_| Some(p))
            }
            LadderRung::Linear => {
                let fit_std: Vec<Vec<f64>> = fit_rows
                    .iter()
                    .map(|r| spec.cols.iter().map(|&j| r.features[j]).collect())
                    .collect();
                let std = Standardizer::fit(&fit_std);
                let fit_x: Vec<Vec<f64>> = fit_std.iter().map(|r| std.apply(r)).collect();
                let fit_y: Vec<u8> = fit_rows.iter().map(|r| r.target).collect();
                let w = fit_logistic_std(
                    &fit_x,
                    &fit_y,
                    FIT_L2,
                    LADDER_LINEAR_ITERS,
                    LADDER_LINEAR_LR,
                );
                let cal_logits: Vec<f64> = cal_rows
                    .iter()
                    .map(|r| {
                        let raw: Vec<f64> = spec.cols.iter().map(|&j| r.features[j]).collect();
                        logit(logistic_proba_std(&std.apply(&raw), &w))
                    })
                    .collect();
                let cal_y: Vec<u8> = cal_rows.iter().map(|r| r.target).collect();
                let platt = fit_platt(&cal_logits, &cal_y);
                Box::new(move |i| {
                    let raw: Vec<f64> = spec.cols.iter().map(|&j| bars[i].features[j]).collect();
                    Some(platt.apply(logistic_proba_std(&std.apply(&raw), &w)))
                })
            }
            LadderRung::Fm => {
                let fit_std: Vec<Vec<f64>> = fit_rows
                    .iter()
                    .map(|r| spec.cols.iter().map(|&j| r.features[j]).collect())
                    .collect();
                let std = Standardizer::fit(&fit_std);
                let fit_x: Vec<Vec<f64>> = fit_std.iter().map(|r| std.apply(r)).collect();
                let fit_y: Vec<u8> = fit_rows.iter().map(|r| r.target).collect();
                let mut fm = Fm::init(spec.cols.len(), spec.hidden, LADDER_FM_SEED);
                fm.fit(&fit_x, &fit_y, LADDER_FM_L2, LADDER_FM_ITERS, LADDER_FM_LR);
                let cal_logits: Vec<f64> = cal_rows
                    .iter()
                    .map(|r| {
                        let raw: Vec<f64> = spec.cols.iter().map(|&j| r.features[j]).collect();
                        logit(fm.proba(&std.apply(&raw)))
                    })
                    .collect();
                let cal_y: Vec<u8> = cal_rows.iter().map(|r| r.target).collect();
                let platt = fit_platt(&cal_logits, &cal_y);
                Box::new(move |i| {
                    let raw: Vec<f64> = spec.cols.iter().map(|&j| bars[i].features[j]).collect();
                    Some(platt.apply(fm.proba(&std.apply(&raw))))
                })
            }
            LadderRung::Sequence => {
                // The sequence rung reads the 5 v3 features per step.
                let fit_std: Vec<Vec<f64>> =
                    fit_rows.iter().map(|r| r.features[0..5].to_vec()).collect();
                let std = Standardizer::fit(&fit_std);
                let std_win = |idx: usize| -> Vec<Vec<f64>> {
                    (idx + 1 - spec.window..=idx)
                        .map(|j| std.apply(&bars[j].features[0..5]))
                        .collect()
                };
                let mut windows: Vec<Vec<Vec<f64>>> = Vec::new();
                let mut win_y: Vec<u8> = Vec::new();
                for i in 0..n_fit {
                    if window_valid(bars, i, spec.window, bar_ms) {
                        windows.push(std_win(i));
                        win_y.push(bars[i].target);
                    }
                }
                let mut rnn = SeqRnn::init(spec.hidden, LADDER_SEQ_SEED);
                if !windows.is_empty() {
                    rnn.fit(
                        &windows,
                        &win_y,
                        LADDER_SEQ_L2,
                        LADDER_SEQ_ITERS,
                        LADDER_SEQ_LR,
                    );
                }
                let mut cal_logits: Vec<f64> = Vec::new();
                let mut cal_y: Vec<u8> = Vec::new();
                for i in n_fit..train_end {
                    if window_valid(bars, i, spec.window, bar_ms) {
                        cal_logits.push(logit(rnn.proba(&std_win(i))));
                        cal_y.push(bars[i].target);
                    }
                }
                let platt = fit_platt(&cal_logits, &cal_y);
                let window = spec.window;
                Box::new(move |i| {
                    if !window_valid(bars, i, window, bar_ms) {
                        return None;
                    }
                    let win: Vec<Vec<f64>> = (i + 1 - window..=i)
                        .map(|j| std.apply(&bars[j].features[0..5]))
                        .collect();
                    Some(platt.apply(rnn.proba(&win)))
                })
            }
        };
        let fit_ms = fit_start.elapsed().as_secs_f64() * 1000.0;
        let predict_start = Instant::now();
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for i in a..b {
            if let Some(p) = scorer(i) {
                scored.push((i, clamp01(p)));
            }
        }
        let predict_ms = predict_start.elapsed().as_secs_f64() * 1000.0;
        if scored.is_empty() {
            continue;
        }
        total_fit_ms += fit_ms;
        total_predict_ms += predict_ms;
        let rows: Vec<(u8, f64)> = scored.iter().map(|(i, p)| (bars[*i].target, *p)).collect();
        let (acc, brier, ll, _bal) = score_rows(&rows);
        for (i, p) in &scored {
            predictions.push(LadderPrediction {
                fold: fold_idx,
                row: *i,
                time_ms: bars[*i].time_ms,
                target: bars[*i].target,
                proba: *p,
            });
        }
        per_fold.push(LadderFoldMetrics {
            fold: fold_idx,
            n_train: train_end,
            n_test: b - a,
            n_scored: scored.len(),
            accuracy: acc,
            brier,
            log_loss: ll,
            fit_ms,
            predict_ms,
        });
    }
    if predictions.is_empty() {
        return None;
    }
    let n_oos = predictions.len();
    let rows: Vec<(u8, f64)> = predictions.iter().map(|r| (r.target, r.proba)).collect();
    let (acc, brier, ll, bal) = score_rows(&rows);
    let brier_rows: Vec<f64> = rows
        .iter()
        .map(|(y, p)| (p - f64::from(*y)).powi(2))
        .collect();
    let brier_ci = block_bootstrap_mean_ci(
        &brier_rows,
        ACCURACY_BLOCK_BARS,
        BOOTSTRAP_RESAMPLES,
        LADDER_BOOTSTRAP_SEED ^ (spec.rung.rank() as u64).wrapping_mul(0x9E37_79B9),
    );
    let n_pos_oos = predictions.iter().filter(|r| r.target == 1).count();
    Some(RungEval {
        id: spec.id.clone(),
        rung: spec.rung,
        n_params: spec.n_params(),
        n_labeled: n,
        n_oos,
        n_pos_oos,
        n_neg_oos: n_oos - n_pos_oos,
        n_unscored: n - n_oos,
        accuracy: acc,
        baseline: f64::NAN,
        brier,
        brier_ci,
        log_loss: ll,
        balanced_accuracy: bal,
        paired_brier_vs_linear: None,
        paired_brier_vs_best: None,
        fit_ms: total_fit_ms,
        predict_ms: total_predict_ms,
        per_fold,
        predictions,
    })
}

/// Full ladder evaluation: the four main rungs, the preregistered
/// selection, and the four ablations. Returns `None` on thin data.
pub fn evaluate_ladder(
    bars: &[P2Bar],
    bar_ms: i64,
    n_splits: usize,
    horizon: usize,
) -> Option<LadderEval> {
    let mut rungs: Vec<RungEval> = Vec::new();
    for spec in main_rungs() {
        rungs.push(eval_variant(bars, bar_ms, n_splits, horizon, &spec)?);
    }
    // Majority baseline per rung: the majority rung's predicted
    // label on the same scored rows.
    let majority = rungs
        .iter()
        .find(|r| r.rung == LadderRung::Majority)
        .expect("majority rung evaluated");
    let maj_label: std::collections::HashMap<usize, bool> = majority
        .predictions
        .iter()
        .map(|p| (p.row, p.proba > 0.5))
        .collect();
    let linear = rungs
        .iter()
        .find(|r| r.rung == LadderRung::Linear)
        .expect("linear rung evaluated");
    let lin_brier: std::collections::HashMap<usize, f64> = linear
        .predictions
        .iter()
        .map(|p| (p.row, (p.proba - f64::from(p.target)).powi(2)))
        .collect();
    for rung in rungs.iter_mut() {
        let base_correct: Vec<f64> = rung
            .predictions
            .iter()
            .map(|p| f64::from(maj_label.get(&p.row).copied().unwrap_or(false) == (p.target == 1)))
            .collect();
        rung.baseline = mean(&base_correct);
        if rung.rung != LadderRung::Linear {
            let diffs: Vec<f64> = rung
                .predictions
                .iter()
                .filter_map(|p| {
                    lin_brier
                        .get(&p.row)
                        .map(|lb| (p.proba - f64::from(p.target)).powi(2) - lb)
                })
                .collect();
            if !diffs.is_empty() {
                let d = mean(&diffs);
                let ci = block_bootstrap_mean_ci(
                    &diffs,
                    ACCURACY_BLOCK_BARS,
                    BOOTSTRAP_RESAMPLES,
                    LADDER_BOOTSTRAP_SEED ^ 0xD1FF,
                );
                rung.paired_brier_vs_linear = Some((d, ci));
            }
        }
    }
    // Preregistered selection: the simplest rung whose paired
    // Brier difference against the best rung is within one
    // bootstrap standard error of zero. The best rung's own
    // difference is zero by construction, so a rung always qualifies.
    let best = rungs.iter().map(|r| r.brier).fold(f64::INFINITY, f64::min);
    let best_idx = rungs
        .iter()
        .position(|r| r.brier == best)
        .expect("a best rung exists");
    let best_id = rungs[best_idx].id.clone();
    let best_se = ci_to_se(rungs[best_idx].brier_ci);
    let best_brier_map: std::collections::HashMap<usize, f64> = rungs[best_idx]
        .predictions
        .iter()
        .map(|p| (p.row, (p.proba - f64::from(p.target)).powi(2)))
        .collect();
    for rung in rungs.iter_mut() {
        if rung.id == best_id {
            continue;
        }
        let diffs: Vec<f64> = rung
            .predictions
            .iter()
            .filter_map(|p| {
                best_brier_map
                    .get(&p.row)
                    .map(|bb| (p.proba - f64::from(p.target)).powi(2) - bb)
            })
            .collect();
        if !diffs.is_empty() {
            let d = mean(&diffs);
            let ci = block_bootstrap_mean_ci(
                &diffs,
                ACCURACY_BLOCK_BARS,
                BOOTSTRAP_RESAMPLES,
                LADDER_BOOTSTRAP_SEED ^ 0xB357,
            );
            rung.paired_brier_vs_best = Some((d, ci));
        }
    }
    let mut ordered: Vec<&RungEval> = rungs.iter().collect();
    ordered.sort_by_key(|r| r.rung.rank());
    let selected = ordered
        .iter()
        .find(|r| match &r.paired_brier_vs_best {
            // The best rung itself, or a rung no worse than the best
            // within one standard error of their paired difference.
            None => r.id == best_id,
            Some((d, ci)) => *d <= ci_to_se(*ci),
        })
        .map(|r| r.id.clone())
        .unwrap_or_else(|| best_id.clone());
    let mut ablations: Vec<AblationEval> = Vec::new();
    for spec in ablation_variants() {
        if let Some(ev) = eval_variant(bars, bar_ms, n_splits, horizon, &spec) {
            ablations.push(AblationEval {
                id: ev.id.clone(),
                rung: ev.rung,
                n_params: ev.n_params,
                n_oos: ev.n_oos,
                accuracy: ev.accuracy,
                brier: ev.brier,
                log_loss: ev.log_loss,
                fit_ms: ev.fit_ms,
                predict_ms: ev.predict_ms,
            });
        }
    }
    Some(LadderEval {
        schema: LADDER_SCHEMA.to_string(),
        n_labeled: bars.len(),
        n_splits,
        horizon_bars: horizon,
        bar_ms,
        rungs,
        selected,
        best_brier: best,
        best_brier_se: best_se,
        ablations,
    })
}

/// One-line human summary of a ladder report, naming the selected
/// rung, the best Brier score, and each rung's paired difference
/// against the best rung.
pub fn ladder_summary(ev: &LadderEval) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "ladder ({} labeled rows, {} splits, horizon {}): selected {} \
         (best brier {:.4})\n",
        ev.n_labeled, ev.n_splits, ev.horizon_bars, ev.selected, ev.best_brier
    ));
    for r in &ev.rungs {
        let paired = match &r.paired_brier_vs_best {
            Some((d, ci)) => format!("paired vs best {d:.4} [{:.4}, {:.4}]", ci.0, ci.1),
            None => "best rung".to_string(),
        };
        s.push_str(&format!(
            "  {}: acc {:.4} vs majority {:.4}, brier {:.4} [{:.4}, {:.4}], log loss {:.4}, \
             params {}, fit {:.0} ms + predict {:.0} ms, {} scored, {}\n",
            r.id,
            r.accuracy,
            r.baseline,
            r.brier,
            r.brier_ci.0,
            r.brier_ci.1,
            r.log_loss,
            r.n_params,
            r.fit_ms,
            r.predict_ms,
            r.n_oos,
            paired
        ));
    }
    for a in &ev.ablations {
        s.push_str(&format!(
            "  ablation {}: brier {:.4}, log loss {:.4}, params {}, {} scored\n",
            a.id, a.brier, a.log_loss, a.n_params, a.n_oos
        ));
    }
    s
}
