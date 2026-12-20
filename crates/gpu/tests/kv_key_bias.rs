//! The rows a quantized Qwen2 cache holds beside the packed ones: the angle
//! rows of its split K bias (`model_io::splits_key_bias`) and the FP16 first
//! and recent rows (`model_io::keeps_recent_rows`).
#![cfg(target_os = "macos")]

use model_io::{KvQuant, KV_RECENT_FIRST_ROWS, KV_RECENT_WINDOW};
use turbospark_gpu::{KvCacheManager, MetalContext, RecentSplit};

fn toy_arch(family: model_io::ModelFamily) -> model_io::ArchConfig {
    let mut arch = model_io::known_architecture(model_io::ModelFamily::Llama);
    arch.family = family;
    arch.num_layers = 2;
    arch.full_attention_layer_mask = vec![1, 1];
    arch.full_head_dim = 64;
    arch
}

/// The angle rows exist only where the K rows leave their bias out, and the
/// buffer holds one row for every position the cache does.
#[test]
fn key_angle_rows_exist_only_for_a_quantized_qwen2_cache() {
    let context = MetalContext::new().unwrap();
    let kv4 = KvQuant::TurboQuant {
        k_bits: 4,
        v_bits: 4,
    };
    let open = |family, quant| {
        let arch = toy_arch(family);
        KvCacheManager::new_with_kv_quant(context.device(), &arch, 32, false, None, 8, None, quant)
            .expect("open")
    };
    let qwen2 = open(model_io::ModelFamily::Qwen2Dense, kv4);
    let (buffer, offset) = qwen2.key_angle_slot(31).expect("angle rows");
    assert_eq!(offset, 31 * 64 * 2);
    assert_eq!(buffer.length(), 32 * 64 * 2);
    assert!(open(model_io::ModelFamily::Qwen2Dense, KvQuant::Off)
        .key_angle_slot(0)
        .is_none());
    assert!(open(model_io::ModelFamily::Llama, kv4)
        .key_angle_slot(0)
        .is_none());
}

/// Recent rows follow the same rule as the angle rows, skip the layer that is
/// not quantized, and send a pass that would cross the ring's end back for a
/// shorter run.
#[test]
fn recent_rows_exist_only_on_quantized_qwen2_layers() {
    const SLOTS: usize = KV_RECENT_FIRST_ROWS + KV_RECENT_WINDOW;
    let context = MetalContext::new().unwrap();
    let kv4 = KvQuant::TurboQuant {
        k_bits: 4,
        v_bits: 4,
    };
    let open = |family, quant| {
        let mut arch = toy_arch(family);
        arch.num_layers = 3;
        arch.full_attention_layer_mask = vec![1; 3];
        KvCacheManager::new_with_kv_quant(
            context.device(),
            &arch,
            1024,
            false,
            None,
            8,
            None,
            quant,
        )
        .expect("open")
    };
    for (family, quant) in [
        (model_io::ModelFamily::Qwen2Dense, KvQuant::Off),
        (model_io::ModelFamily::Llama, kv4),
    ] {
        let plain = open(family, quant);
        assert!(!plain.keeps_recent_rows());
        assert!(plain.recent_slot(0, 0).is_none());
        assert_eq!(plain.recent_run(5), usize::MAX);
    }

    // Only a cache that scores packed rows beside FP16 ones corrects the
    // packed norms; every other family keeps the bytes it had.
    let corrects = |kv: &KvCacheManager| kv.quant_tables().map(|t| t.k.corrects_norm);
    assert_eq!(
        corrects(&open(model_io::ModelFamily::Llama, kv4)),
        Some(false)
    );

    let mut qwen2 = open(model_io::ModelFamily::Qwen2Dense, kv4);
    assert_eq!(corrects(&qwen2), Some(true));
    assert!(qwen2.recent_slot(1, 0).is_some());
    assert!(qwen2.recent_slot(2, 0).is_none(), "the last layer is FP16");
    assert_eq!(qwen2.recent_run(SLOTS - 3), 3);
    assert_eq!(qwen2.recent_run(SLOTS), KV_RECENT_WINDOW);

    for start in (0..600).step_by(60) {
        qwen2.claim_recent_rows(start, 60);
    }
    assert_eq!(
        qwen2.recent_split(600),
        Some(RecentSplit {
            first: KV_RECENT_FIRST_ROWS,
            recent: 600 - KV_RECENT_WINDOW,
        })
    );
}
