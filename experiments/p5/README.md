# P5: More real sessions, regime transfer and falsification (part 1 of 2)

One recorded session of about 3.26 hours is too narrow to establish
whether short-horizon order-flow signals persist across days and
market conditions. P5 runs the transfer question on independently
captured sessions. Part 1 settles the input contract, the partition,
and the measured baseline regimes before any model result is computed
on the new sessions. Part 2 runs the model comparisons.

## Source contract

`manifest.json` records 26 independent BTCUSDT sessions, each about
30 minutes, captured by the toxicflow recorder from the public
market-data endpoints `wss://data-stream.binance.vision` (aggregate
trades and 100 ms depth) and `https://data-api.binance.vision` (depth
snapshot), with no account or API key. Together they hold 1,057,229
trades and 466,484 quotes over a 44.48-day span, starting in four UTC
windows (about 01:36, 07:36, 14:36, and 20:36, plus two replacement
captures) on Mondays, Wednesdays, Fridays, and Sundays. Six sessions
start on a Sunday; no Saturday, Tuesday, or Thursday session is in
the sample, and part 2 claims must respect that coverage.

Raw captures stay local and are not committed. The manifest records
the SHA-256 checksum and byte count of every session file, the exact
event-time span, trade and quote counts, and resync accounting (one
resync per session, the initial snapshot merge). Three failed empty
captures are excluded and named by the runner; no chunk of a longer
recording is relabelled as a session. Validation in
`src/session_study.rs` refuses duplicate session ids or checksums,
overlapping or out-of-order sessions, a symbol other than BTCUSDT,
and any partition that is not the predeclared chronological suffix.

## Partition

Sessions are ordered by first recorded event and partitioned by whole
session, so no event sits on both sides and every session is separated
from its neighbours by a gap. The first 20 sessions are development.
The final 6 sessions are one confirmation set, frozen in part 1
before any per-session model result exists. Part 1 records only their
provenance and time coverage: their parquet files are hashed, never
parsed, and they appear in no baseline row or summary. Both partitions
cover all four UTC windows and include Sunday sessions, so the
confirmation set is not a single-regime slice.

## Baseline capture

`baseline.json` measures the development sessions only: trade rate,
volume, signed volume imbalance, mean and median quoted spread,
realized and hourly-scaled mid-price volatility, mid change, largest
quote gap, quote coverage against the nominal 100 ms cadence, and
resyncs, with cross-session heterogeneity for each quantity. The
runner is `examples/p5_baseline.rs`; it refuses parsed counts that
disagree with session metadata and never opens a confirmation
parquet file.

The development sessions contrast strongly on measured conditions,
which is what makes the part 2 transfer test meaningful: trade rate
runs from 2.38 to 74.75 trades per second (31.4x, median 14.42),
hourly-scaled volatility from 6.29 to 162.19 bps (25.8x, median
44.27), and mean quoted spread from 0.00128 to 0.00809 bps (6.3x,
median 0.00184). Quote coverage stays between 0.988 and 1.000 of the
nominal cadence, and the largest quote gap in any development
session is 250 ms, so collector gaps do not drive the contrast.

## What part 1 does not show

Part 1 supports no claim that any signal persists across sessions.
It establishes that the input sample is independent, checksummed,
gap-separated, and regime-contrasting, and it freezes the untouched
confirmation set. Whether model comparisons survive new days and
changing conditions, including a candid null across sessions if that
is what the data shows, is the part 2 result. The parent study stays
open after part 1.
