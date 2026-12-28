//! toxicflow: order-flow toxicity on free crypto data.

pub mod booksync;
pub mod direction;
pub mod direction_manifest;
pub mod event_time;
pub mod evidence;
pub mod fault_injection;
pub mod hazard;
pub mod metrics;
pub mod model_ladder;
pub mod net;
pub mod online;
pub mod oracle;
pub mod orderbook;
pub mod predict;
pub mod quality;
pub mod recorder;
pub mod replay;
pub mod robustness;
pub mod sampling;
pub mod session_study;
pub mod session_transfer;
pub mod speed;
pub mod storage;
pub mod strategy;
pub mod streaming;
pub mod sweep;
