//! Regression tests for shared replay lineage.
//!
//! Every feature used to own a copy of its full source list, so a
//! segment of n applied depth updates retained O(n^2) lineage
//! entries across its touch and imbalance features and the digest
//! formatted the expanded list per feature. Features now cite a
//! prefix of one shared append-only log per snapshot segment.

use toxicflow::replay::{replay, Lineage};
use toxicflow::storage::JournalRecord;

fn snapshot(last_update_id: i64) -> JournalRecord {
    JournalRecord::Snapshot {
        last_update_id,
        bids: vec![(100.0, 5.0)],
        asks: vec![(100.1, 4.0)],
    }
}

fn depth(time_ms: i64, update_id: i64) -> JournalRecord {
    JournalRecord::Depth {
        time_ms,
        u_first: update_id,
        u_last: update_id,
        bids: vec![(100.0, 5.0)],
        asks: vec![],
    }
}

#[test]
fn long_segment_lineage_is_exact_and_prefix_isolated() {
    // One snapshot plus 20,000 applied depth updates. With a copied
    // source list per feature this retained about 400 million
    // lineage entries across touches and imbalances; the shared log
    // retains one entry per observation.
    let n = 20_000usize;
    let mut records = vec![
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        snapshot(100),
    ];
    for i in 0..n {
        records.push(depth(1_000 + i as i64 * 100, 101 + i as i64));
    }
    let out = replay(&records);
    assert_eq!(out.touches.len(), n);
    assert_eq!(out.imbalances.len(), n);
    assert_eq!(out.quotes.len(), n);

    // The first feature still cites only the snapshot, even though
    // the shared log grew by 20,000 entries after it was emitted.
    assert_eq!(out.touches[0].lineage.sources(), vec![1]);
    assert_eq!(out.imbalances[0].lineage.len(), 1);

    // A middle feature cites the snapshot plus every applied depth
    // sequence before its own, in order.
    let mid = &out.touches[999];
    assert_eq!(mid.lineage.len(), 1_000);
    assert_eq!(mid.lineage.iter().next(), Some(1));
    assert_eq!(mid.lineage.last(), Some(1_000));
    assert!(mid.lineage.contains(500));
    assert!(!mid.lineage.contains(mid.as_of.0));

    // The last feature cites 20,000 sources ending at the previous
    // depth sequence, strictly before its own as-of sequence.
    let last = out.touches.last().unwrap();
    assert_eq!(last.lineage.len(), n);
    assert_eq!(last.lineage.last(), Some(n as u64));
    assert_eq!(last.as_of.0, n as u64 + 1);
    assert_eq!(last.lineage.iter().count(), n);

    // Touch and imbalance features from the same event cite the
    // same lineage.
    assert_eq!(out.touches[123].lineage, out.imbalances[123].lineage);

    // The digest is deterministic over the long journal.
    assert_eq!(replay(&records).digest, out.digest);
}

#[test]
fn resync_segment_does_not_rewrite_earlier_lineage() {
    let records = vec![
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        snapshot(100),
        depth(1_000, 101),
        depth(1_100, 102),
        // Update 103 never arrives: a gap invalidates the reducer.
        depth(1_200, 104),
        snapshot(104),
        depth(1_300, 105),
    ];
    let out = replay(&records);
    assert_eq!(out.touches.len(), 3);
    // Earlier features keep citing the first segment's sources.
    assert_eq!(out.touches[0].lineage.sources(), vec![1]);
    assert_eq!(out.touches[1].lineage.sources(), vec![1, 2]);
    // The post-resync feature cites only the new snapshot.
    assert_eq!(out.touches[2].lineage.sources(), vec![5]);
    assert_eq!(out.imbalances[2].lineage.sources(), vec![5]);
}

#[test]
fn lineage_value_semantics_across_logs() {
    let a = Lineage::from_sources(vec![1, 2, 3]);
    let b = Lineage::from_sources(vec![1, 2, 3]);
    let c = Lineage::from_sources(vec![1, 2]);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(a.len(), 3);
    assert!(!a.is_empty());
    assert_eq!(a.sources(), vec![1, 2, 3]);
    assert_eq!(a.iter().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(a.last(), Some(3));
    assert!(a.contains(2));
    assert!(!a.contains(4));

    let empty = Lineage::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.sources(), Vec::<u64>::new());
    assert_eq!(empty.last(), None);
    assert_eq!(Lineage::default(), empty);
}
