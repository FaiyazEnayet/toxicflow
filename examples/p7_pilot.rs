//! P7 event-time pilot runner: prints the deterministic pilot manifest.
//!
//! Usage:
//!   p7_pilot > experiments/p7/manifest.txt
//!
//! The manifest is rendered entirely by the library
//! (`toxicflow::event_time::p7_manifest`), so the checked-in file is a
//! byte-exact copy of what the library produces. The integration tests
//! pin `experiments/p7/manifest.txt` against the library manifest.

use toxicflow::event_time::p7_manifest;

fn main() {
    print!("{p7_manifest}", p7_manifest = p7_manifest());
}
