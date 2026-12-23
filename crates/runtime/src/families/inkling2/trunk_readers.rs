//! GPU work that names the memory-mapped trunk without the runner waiting on
//! it: the open-time prewarm and the opt-in keep-warm thread (`prefill.rs`).
//!
//! The trunk is a no-copy Metal buffer over a file mapping. Metal retains the
//! buffer object, not the mapping, so both have to end before the runner
//! unmaps it. Dropping this ends both, and it is a runner field declared
//! before `weights` because fields drop in declaration order. They cannot
//! live in `RealInkling2State`, which drops after it.

#[derive(Default)]
pub(crate) struct TrunkReaders {
    /// The open-time prewarm, held with `waiting_on_drop` until a real pass
    /// has finished behind it.
    pub(crate) prewarm: Option<gpu::CommittedPass>,
    /// `TURBOSPARK_INKLING2_KEEPWARM_MS`. Its drop joins the thread.
    pub(crate) keep_warm: Option<gpu::KeepWarm>,
    /// Runs when the readers drop.
    #[cfg(test)]
    probe: tests::Probe,
}

#[cfg(test)]
mod tests {
    use turbospark_repack::build_synthetic_dense_llama_install;

    use crate::real_forward::RealForwardRunner;

    #[derive(Default)]
    pub(super) struct Probe(Option<Box<dyn FnOnce() + Send>>);

    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(run) = self.0.take() {
                run();
            }
        }
    }

    /// The trunk must still be mapped when its readers stop, which is what
    /// their place in the runner decides. The probe reads it through a
    /// retained buffer object, as a tick or the prewarm would. If the mapping
    /// is already gone this dies of a memory fault rather than an assertion.
    #[test]
    fn the_trunk_is_still_mapped_when_its_readers_drop() {
        let dir = std::env::temp_dir().join(format!("turbospark-readers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arch = build_synthetic_dense_llama_install(&dir, 64, 2, "readers").expect("install");
        let mut runner = RealForwardRunner::open(&dir, arch).expect("opens");
        let _ = std::fs::remove_dir_all(&dir);

        let trunk = runner.weights.buffer().to_owned();
        let halves = (trunk.length() / 2) as usize;
        let before = gpu::read_buffer_f16(&trunk, 0, halves);
        let (seen, reads) = std::sync::mpsc::channel();
        runner.trunk_readers.probe = Probe(Some(Box::new(move || {
            let bits: Vec<u16> = gpu::read_buffer_f16(&trunk, 0, halves)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            seen.send(bits).unwrap();
        })));
        drop(runner);
        let want: Vec<u16> = before.iter().map(|v| v.to_bits()).collect();
        assert_eq!(reads.try_recv().expect("the readers dropped"), want);
    }
}
