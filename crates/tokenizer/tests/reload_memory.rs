//! A dropped tokenizer must not leave its word cache behind on the thread
//! that used it. Alone in its binary: the count is process-wide.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering};

use turbospark_tokenizer::MfTokenizer;

static LIVE: AtomicIsize = AtomicIsize::new(0);

struct Counting;

// SAFETY: every call goes to `System` unchanged; only a counter is added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_dropped_tokenizer_leaves_no_word_cache_on_its_thread() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let words: String = (0..5000).map(|i| format!(" word{i}")).collect();
    let mut expected = None;
    let mut reload = || {
        let tok = MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load");
        let ids = tok.encode(&words, false);
        assert_eq!(expected.get_or_insert_with(|| ids.clone()), &ids);
    };
    // The first rounds fill process-wide statics (compiled regexes).
    reload();
    reload();
    let before = LIVE.load(Ordering::Relaxed);
    for _ in 0..5 {
        reload();
    }
    let left = LIVE.load(Ordering::Relaxed) - before;
    assert!(left < 64 * 1024, "5 reloads left {left} bytes");
}
