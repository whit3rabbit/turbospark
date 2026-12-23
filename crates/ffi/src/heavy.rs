//! Shared process-wide heavyweight exclusion.
pub use runtime::heavy::HeavyWorkGuard;

/// The permit is process-wide and unit tests share one process. A test that
/// takes it, or opens an audio session (which refuses a busy device), holds
/// this so it never meets another test's permit.
#[cfg(test)]
pub(crate) fn serial_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}
