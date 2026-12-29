use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use toxicflow::metrics::{ofi_event as rust_ofi_event, BarError, Quote, Trade};
use toxicflow::streaming::{
    verify_parity as rust_verify_parity, BucketOutput as RustBucketOutput,
    FinalizedBar as RustFinalizedBar, ParityReport as RustParityReport, StreamError, StreamEvent,
    StreamOutput, StreamingConfig as RustStreamingConfig, StreamingEngine as RustStreamingEngine,
};
use toxicflow::sweep::{
    run_sweep as rust_run_sweep, SweepGrid, SweepIntermediates as RustSweepIntermediates,
};

fn stream_err_to_py(err: StreamError) -> PyErr {
    match err {
        StreamError::Finished => PyRuntimeError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn bar_err_to_py(err: BarError) -> PyErr {
    PyValueError::new_err(format!("{err:?}"))
}

fn trades_from_arrays(
    time_ms: &PyReadonlyArray1<'_, i64>,
    price: &PyReadonlyArray1<'_, f64>,
    qty: &PyReadonlyArray1<'_, f64>,
    is_buyer_maker: &PyReadonlyArray1<'_, bool>,
) -> PyResult<Vec<Trade>> {
    let t = time_ms.as_slice()?;
    let p = price.as_slice()?;
    let q = qty.as_slice()?;
    let m = is_buyer_maker.as_slice()?;
    let n = t.len();
    if p.len() != n || q.len() != n || m.len() != n {
        return Err(PyValueError::new_err(
            "trade arrays must have identical lengths",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(Trade {
            time_ms: t[i],
            price: p[i],
            qty: q[i],
            is_buyer_maker: m[i],
        });
    }
    Ok(out)
}

fn quotes_from_arrays(
    time_ms: &PyReadonlyArray1<'_, i64>,
    bid_px: &PyReadonlyArray1<'_, f64>,
    bid_sz: &PyReadonlyArray1<'_, f64>,
    ask_px: &PyReadonlyArray1<'_, f64>,
    ask_sz: &PyReadonlyArray1<'_, f64>,
    segment: &PyReadonlyArray1<'_, u32>,
) -> PyResult<Vec<Quote>> {
    let t = time_ms.as_slice()?;
    let bp = bid_px.as_slice()?;
    let bs = bid_sz.as_slice()?;
    let ap = ask_px.as_slice()?;
    let a_sz = ask_sz.as_slice()?;
    let seg = segment.as_slice()?;
    let n = t.len();
    if bp.len() != n || bs.len() != n || ap.len() != n || a_sz.len() != n || seg.len() != n {
        return Err(PyValueError::new_err(
            "quote arrays must have identical lengths",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(Quote {
            time_ms: t[i],
            bid_px: bp[i],
            bid_sz: bs[i],
            ask_px: ap[i],
            ask_sz: a_sz[i],
            segment: seg[i],
        });
    }
    Ok(out)
}

#[pyclass(name = "StreamingConfig")]
#[derive(Clone, Copy)]
pub struct PyStreamingConfig {
    inner: RustStreamingConfig,
}

#[pymethods]
impl PyStreamingConfig {
    #[new]
    fn new(
        bar_ms: i64,
        bucket_vol: f64,
        vpin_window: usize,
        lambda_window: usize,
    ) -> PyResult<Self> {
        let inner = RustStreamingConfig::new(bar_ms, bucket_vol, vpin_window, lambda_window)
            .map_err(stream_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn bar_ms(&self) -> i64 {
        self.inner.bar_ms
    }

    #[getter]
    fn bucket_vol(&self) -> f64 {
        self.inner.bucket_vol
    }

    #[getter]
    fn vpin_window(&self) -> usize {
        self.inner.vpin_window
    }

    #[getter]
    fn lambda_window(&self) -> usize {
        self.inner.lambda_window
    }

    fn __repr__(&self) -> String {
        format!(
            "StreamingConfig(bar_ms={}, bucket_vol={}, vpin_window={}, lambda_window={})",
            self.inner.bar_ms,
            self.inner.bucket_vol,
            self.inner.vpin_window,
            self.inner.lambda_window
        )
    }
}

#[pyclass(name = "FinalizedBar")]
#[derive(Clone, Copy)]
pub struct PyFinalizedBar {
    #[pyo3(get)]
    bar_index: u64,
    #[pyo3(get)]
    time_ms: i64,
    #[pyo3(get)]
    ofi: f64,
    #[pyo3(get)]
    mid: f64,
    #[pyo3(get)]
    spread: f64,
    #[pyo3(get)]
    imbalance: f64,
    #[pyo3(get)]
    depth_mean: f64,
    #[pyo3(get)]
    micro_disp: f64,
    #[pyo3(get)]
    n_quotes: usize,
    #[pyo3(get)]
    observed: bool,
    #[pyo3(get)]
    segment_boundary: bool,
    #[pyo3(get)]
    quote_age_ms: i64,
    #[pyo3(get)]
    signed_vol: f64,
    #[pyo3(get)]
    trade_vol: f64,
    #[pyo3(get)]
    n_trades: usize,
    #[pyo3(get)]
    dmid: Option<f64>,
    #[pyo3(get)]
    gap_before: bool,
    #[pyo3(get)]
    lambda_value: Option<(f64, f64)>,
    #[pyo3(get)]
    vpin: Option<f64>,
}

impl From<RustFinalizedBar> for PyFinalizedBar {
    fn from(b: RustFinalizedBar) -> Self {
        Self {
            bar_index: b.bar_index,
            time_ms: b.time_ms,
            ofi: b.ofi,
            mid: b.mid,
            spread: b.spread,
            imbalance: b.imbalance,
            depth_mean: b.depth_mean,
            micro_disp: b.micro_disp,
            n_quotes: b.n_quotes,
            observed: b.observed,
            segment_boundary: b.segment_boundary,
            quote_age_ms: b.quote_age_ms,
            signed_vol: b.signed_vol,
            trade_vol: b.trade_vol,
            n_trades: b.n_trades,
            dmid: b.dmid,
            gap_before: b.gap_before,
            lambda_value: b.lambda,
            vpin: b.vpin,
        }
    }
}

#[pymethods]
impl PyFinalizedBar {
    fn __repr__(&self) -> String {
        format!(
            "FinalizedBar(bar_index={}, time_ms={}, ofi={}, mid={}, observed={})",
            self.bar_index, self.time_ms, self.ofi, self.mid, self.observed
        )
    }
}

#[pyclass(name = "BucketOutput")]
#[derive(Clone, Copy)]
pub struct PyBucketOutput {
    #[pyo3(get)]
    bucket_index: u64,
    #[pyo3(get)]
    time_ms: i64,
    #[pyo3(get)]
    buy_vol: f64,
    #[pyo3(get)]
    sell_vol: f64,
    #[pyo3(get)]
    imbalance: f64,
    #[pyo3(get)]
    vpin: f64,
}

impl From<RustBucketOutput> for PyBucketOutput {
    fn from(b: RustBucketOutput) -> Self {
        Self {
            bucket_index: b.bucket_index,
            time_ms: b.bucket.time_ms,
            buy_vol: b.bucket.buy_vol,
            sell_vol: b.bucket.sell_vol,
            imbalance: b.bucket.imbalance,
            vpin: b.vpin,
        }
    }
}

#[pymethods]
impl PyBucketOutput {
    fn __repr__(&self) -> String {
        format!(
            "BucketOutput(bucket_index={}, time_ms={}, imbalance={}, vpin={})",
            self.bucket_index, self.time_ms, self.imbalance, self.vpin
        )
    }
}

#[pyclass(name = "ParityReport")]
#[derive(Clone)]
pub struct PyParityReport {
    #[pyo3(get)]
    bars: usize,
    #[pyo3(get)]
    buckets: usize,
    #[pyo3(get)]
    max_ofi_diff: f64,
    #[pyo3(get)]
    max_touch_diff: f64,
    #[pyo3(get)]
    max_flow_diff: f64,
    #[pyo3(get)]
    max_lambda_diff: f64,
    #[pyo3(get)]
    max_bucket_diff: f64,
    #[pyo3(get)]
    max_vpin_diff: f64,
    #[pyo3(get)]
    first_mismatch: Option<String>,
}

impl From<RustParityReport> for PyParityReport {
    fn from(r: RustParityReport) -> Self {
        Self {
            bars: r.bars,
            buckets: r.buckets,
            max_ofi_diff: r.max_ofi_diff,
            max_touch_diff: r.max_touch_diff,
            max_flow_diff: r.max_flow_diff,
            max_lambda_diff: r.max_lambda_diff,
            max_bucket_diff: r.max_bucket_diff,
            max_vpin_diff: r.max_vpin_diff,
            first_mismatch: r.first_mismatch,
        }
    }
}

#[pymethods]
impl PyParityReport {
    fn ok(&self) -> bool {
        self.first_mismatch.is_none()
    }

    fn __repr__(&self) -> String {
        format!(
            "ParityReport(ok={}, bars={}, buckets={}, max_ofi_diff={}, max_vpin_diff={}, max_lambda_diff={})",
            self.ok(),
            self.bars,
            self.buckets,
            self.max_ofi_diff,
            self.max_vpin_diff,
            self.max_lambda_diff
        )
    }
}

fn outputs_to_py(py: Python<'_>, outputs: Vec<StreamOutput>) -> PyResult<Vec<PyObject>> {
    let mut out = Vec::with_capacity(outputs.len());
    for item in outputs {
        match item {
            StreamOutput::Bar(b) => out.push(Py::new(py, PyFinalizedBar::from(b))?.into_any()),
            StreamOutput::Bucket(b) => out.push(Py::new(py, PyBucketOutput::from(b))?.into_any()),
        }
    }
    Ok(out)
}

#[pyclass(name = "StreamingEngine")]
pub struct PyStreamingEngine {
    inner: RustStreamingEngine,
}

#[pymethods]
impl PyStreamingEngine {
    #[new]
    fn new(config: &PyStreamingConfig) -> PyResult<Self> {
        let inner = RustStreamingEngine::new(config.inner).map_err(stream_err_to_py)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (time_ms, bid_px, bid_sz, ask_px, ask_sz, segment=0))]
    fn push_quote(
        &mut self,
        py: Python<'_>,
        time_ms: i64,
        bid_px: f64,
        bid_sz: f64,
        ask_px: f64,
        ask_sz: f64,
        segment: u32,
    ) -> PyResult<Vec<PyObject>> {
        let q = Quote {
            time_ms,
            bid_px,
            bid_sz,
            ask_px,
            ask_sz,
            segment,
        };
        let outs = self
            .inner
            .push(StreamEvent::Quote(q))
            .map_err(stream_err_to_py)?;
        outputs_to_py(py, outs)
    }

    fn push_trade(
        &mut self,
        py: Python<'_>,
        time_ms: i64,
        price: f64,
        qty: f64,
        is_buyer_maker: bool,
    ) -> PyResult<Vec<PyObject>> {
        let t = Trade {
            time_ms,
            price,
            qty,
            is_buyer_maker,
        };
        let outs = self
            .inner
            .push(StreamEvent::Trade(t))
            .map_err(stream_err_to_py)?;
        outputs_to_py(py, outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quotes_numpy(
        &mut self,
        py: Python<'_>,
        time_ms: PyReadonlyArray1<'_, i64>,
        bid_px: PyReadonlyArray1<'_, f64>,
        bid_sz: PyReadonlyArray1<'_, f64>,
        ask_px: PyReadonlyArray1<'_, f64>,
        ask_sz: PyReadonlyArray1<'_, f64>,
        segment: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Vec<PyFinalizedBar>> {
        let quotes = quotes_from_arrays(&time_ms, &bid_px, &bid_sz, &ask_px, &ask_sz, &segment)?;
        let mut bars = Vec::new();
        py.allow_threads(|| -> Result<(), StreamError> {
            for q in quotes {
                for out in self.inner.push(StreamEvent::Quote(q))? {
                    if let StreamOutput::Bar(b) = out {
                        bars.push(PyFinalizedBar::from(b));
                    }
                }
            }
            Ok(())
        })
        .map_err(stream_err_to_py)?;
        Ok(bars)
    }

    fn simulate_bucket_split(
        &self,
        py: Python<'_>,
        time_ms: i64,
        price: f64,
        qty: f64,
        is_buyer_maker: bool,
    ) -> PyResult<(Vec<Py<PyBucketOutput>>, f64, f64, f64, i64)> {
        let t = Trade {
            time_ms,
            price,
            qty,
            is_buyer_maker,
        };
        let (done, buy, sell, filled, end_ms) = self
            .inner
            .simulate_bucket_split(&t)
            .map_err(stream_err_to_py)?;
        let mut buckets = Vec::with_capacity(done.len());
        for (i, b) in done.into_iter().enumerate() {
            let bo = PyBucketOutput {
                bucket_index: self.inner.buckets_completed() + i as u64,
                time_ms: b.time_ms,
                buy_vol: b.buy_vol,
                sell_vol: b.sell_vol,
                imbalance: b.imbalance,
                vpin: 0.0,
            };
            buckets.push(Py::new(py, bo)?);
        }
        Ok((buckets, buy, sell, filled, end_ms))
    }

    fn advance_watermark(&mut self, py: Python<'_>, watermark_ms: i64) -> PyResult<Vec<PyObject>> {
        let outs = self
            .inner
            .advance_watermark(watermark_ms)
            .map_err(stream_err_to_py)?;
        outputs_to_py(py, outs)
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<Vec<PyObject>> {
        let outs = self.inner.finish().map_err(stream_err_to_py)?;
        outputs_to_py(py, outs)
    }

    fn bars_finalized(&self) -> u64 {
        self.inner.bars_finalized()
    }

    fn buckets_completed(&self) -> u64 {
        self.inner.buckets_completed()
    }

    fn vpin(&self) -> Option<f64> {
        self.inner.vpin()
    }

    fn partial_bucket_fill(&self) -> f64 {
        self.inner.partial_bucket_fill()
    }

    fn retained_counts(&self) -> (usize, usize, usize, usize) {
        self.inner.retained_counts()
    }

    fn state_digest(&self) -> u64 {
        self.inner.state_digest()
    }
}

#[pyclass(name = "SweepIntermediates")]
pub struct PySweepIntermediates {
    inner: RustSweepIntermediates,
}

#[pymethods]
impl PySweepIntermediates {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_arrays(
        trade_time_ms: PyReadonlyArray1<'_, i64>,
        trade_price: PyReadonlyArray1<'_, f64>,
        trade_qty: PyReadonlyArray1<'_, f64>,
        trade_is_buyer_maker: PyReadonlyArray1<'_, bool>,
        quote_time_ms: PyReadonlyArray1<'_, i64>,
        quote_bid_px: PyReadonlyArray1<'_, f64>,
        quote_bid_sz: PyReadonlyArray1<'_, f64>,
        quote_ask_px: PyReadonlyArray1<'_, f64>,
        quote_ask_sz: PyReadonlyArray1<'_, f64>,
        quote_segment: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Self> {
        let trades = trades_from_arrays(
            &trade_time_ms,
            &trade_price,
            &trade_qty,
            &trade_is_buyer_maker,
        )?;
        let quotes = quotes_from_arrays(
            &quote_time_ms,
            &quote_bid_px,
            &quote_bid_sz,
            &quote_ask_px,
            &quote_ask_sz,
            &quote_segment,
        )?;
        Ok(Self {
            inner: RustSweepIntermediates::build(&trades, &quotes),
        })
    }

    fn fingerprint(&self) -> u64 {
        self.inner.fingerprint()
    }

    fn trade_count(&self) -> usize {
        self.inner.trade_count()
    }

    fn quote_count(&self) -> usize {
        self.inner.quote_count()
    }

    fn segment_count(&self) -> usize {
        self.inner.segment_count()
    }

    fn cached_counts(&self) -> (usize, usize, usize) {
        self.inner.cached_counts()
    }

    fn ofi_events<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.ofi_events().to_vec().into_pyarray(py)
    }

    fn vpin<'py>(
        &mut self,
        py: Python<'py>,
        n_buckets: usize,
        window: usize,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>) {
        let series = self.inner.vpin(n_buckets, window);
        let mut ts = Vec::with_capacity(series.len());
        let mut vals = Vec::with_capacity(series.len());
        for (t, v) in series {
            ts.push(t);
            vals.push(v);
        }
        (ts.into_pyarray(py), vals.into_pyarray(py))
    }

    #[allow(clippy::type_complexity)]
    fn ofi_bars<'py>(
        &mut self,
        py: Python<'py>,
        bar_ms: i64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let bars = self
            .inner
            .ofi_bars(bar_ms)
            .as_ref()
            .map_err(|e| bar_err_to_py(e.clone()))?;
        let mut ts = Vec::with_capacity(bars.len());
        let mut ofi = Vec::with_capacity(bars.len());
        let mut mid = Vec::with_capacity(bars.len());
        let mut spread = Vec::with_capacity(bars.len());
        let mut imb = Vec::with_capacity(bars.len());
        for &(t, o, m, s, i) in bars {
            ts.push(t);
            ofi.push(o);
            mid.push(m);
            spread.push(s);
            imb.push(i);
        }
        Ok((
            ts.into_pyarray(py),
            ofi.into_pyarray(py),
            mid.into_pyarray(py),
            spread.into_pyarray(py),
            imb.into_pyarray(py),
        ))
    }

    fn kyle_lambda(&mut self, bar_ms: i64, window: usize) -> Vec<Option<(f64, f64)>> {
        self.inner.kyle_lambda(bar_ms, window)
    }

    fn run_sweep<'py>(
        &mut self,
        py: Python<'py>,
        bucket_counts: Vec<usize>,
        vpin_windows: Vec<usize>,
        bar_ms: Vec<i64>,
        lambda_windows: Vec<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let grid = SweepGrid {
            bucket_counts,
            vpin_windows,
            bar_ms,
            lambda_windows,
        };
        let rows = rust_run_sweep(&mut self.inner, &grid);
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let d = PyDict::new(py);
            d.set_item("kind", row.kind)?;
            d.set_item("bucket_count", row.bucket_count)?;
            d.set_item("vpin_window", row.vpin_window)?;
            d.set_item("bar_ms", row.bar_ms)?;
            d.set_item("lambda_window", row.lambda_window)?;
            d.set_item("observations", row.observations)?;
            d.set_item("mean", row.mean)?;
            d.set_item("last", row.last)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyfunction]
#[pyo3(signature = (prev_bid_px, prev_bid_sz, prev_ask_px, prev_ask_sz, bid_px, bid_sz, ask_px, ask_sz))]
#[allow(clippy::too_many_arguments)]
fn ofi_event(
    prev_bid_px: f64,
    prev_bid_sz: f64,
    prev_ask_px: f64,
    prev_ask_sz: f64,
    bid_px: f64,
    bid_sz: f64,
    ask_px: f64,
    ask_sz: f64,
) -> f64 {
    let p = Quote {
        time_ms: 0,
        bid_px: prev_bid_px,
        bid_sz: prev_bid_sz,
        ask_px: prev_ask_px,
        ask_sz: prev_ask_sz,
        segment: 0,
    };
    let q = Quote {
        time_ms: 0,
        bid_px,
        bid_sz,
        ask_px,
        ask_sz,
        segment: 0,
    };
    rust_ofi_event(&p, &q)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn verify_parity(
    trade_time_ms: PyReadonlyArray1<'_, i64>,
    trade_price: PyReadonlyArray1<'_, f64>,
    trade_qty: PyReadonlyArray1<'_, f64>,
    trade_is_buyer_maker: PyReadonlyArray1<'_, bool>,
    quote_time_ms: PyReadonlyArray1<'_, i64>,
    quote_bid_px: PyReadonlyArray1<'_, f64>,
    quote_bid_sz: PyReadonlyArray1<'_, f64>,
    quote_ask_px: PyReadonlyArray1<'_, f64>,
    quote_ask_sz: PyReadonlyArray1<'_, f64>,
    quote_segment: PyReadonlyArray1<'_, u32>,
    config: &PyStreamingConfig,
) -> PyResult<PyParityReport> {
    let trades = trades_from_arrays(
        &trade_time_ms,
        &trade_price,
        &trade_qty,
        &trade_is_buyer_maker,
    )?;
    let quotes = quotes_from_arrays(
        &quote_time_ms,
        &quote_bid_px,
        &quote_bid_sz,
        &quote_ask_px,
        &quote_ask_sz,
        &quote_segment,
    )?;
    let report = rust_verify_parity(&trades, &quotes, config.inner).map_err(stream_err_to_py)?;
    Ok(PyParityReport::from(report))
}

#[pymodule]
fn _toxicflow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStreamingConfig>()?;
    m.add_class::<PyFinalizedBar>()?;
    m.add_class::<PyBucketOutput>()?;
    m.add_class::<PyParityReport>()?;
    m.add_class::<PyStreamingEngine>()?;
    m.add_class::<PySweepIntermediates>()?;
    m.add_function(wrap_pyfunction!(ofi_event, m)?)?;
    m.add_function(wrap_pyfunction!(verify_parity, m)?)?;
    Ok(())
}
