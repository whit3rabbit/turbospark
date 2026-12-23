use super::*;
use crate::{qwen4_exp_125b_a6b, LoadPolicy, ModelFamily};

const GIB: u64 = 1024 * 1024 * 1024;

/// The Qwen4-35B-A3B shape the real install's manifest declares: 40 layers
/// (10 full, 30 gated-DeltaNet), hidden 2048, 4 hyper-connection streams,
/// 2 full KV heads of 256, GDN 16 K heads and 32 V heads of 128, conv 4,
/// QSA ratio 4 with one 128-wide key head, vocab 248,320.
fn qwen4_35b() -> ArchConfig {
    let mut arch = qwen4_exp_125b_a6b();
    arch.hidden_size = 2048;
    arch.num_layers = 40;
    arch.full_attention_layer_mask = (0..40).map(|i| if i % 4 == 3 { 1 } else { 2 }).collect();
    arch.num_full_kv_heads = 2;
    arch.full_head_dim = 256;
    arch.linear_attention.num_k_heads = 16;
    arch.linear_attention.num_v_heads = 32;
    arch.linear_attention.key_head_dim = 128;
    arch.linear_attention.value_head_dim = 128;
    arch.linear_attention.conv_kernel_size = 4;
    arch.hyper_connections.mult = 4;
    arch.compressed_attention.csa_compress_rate = 4;
    arch.compressed_attention.index_head_dim = 128;
    arch.compressed_attention.index_kv_heads = 1;
    arch.compressed_attention.index_top_k = 512;
    arch.vocab_size = 248_320;
    arch
}

/// A small synthetic shape, every term worked by hand below.
fn tiny() -> ArchConfig {
    let mut arch = qwen4_exp_125b_a6b();
    arch.hidden_size = 64;
    arch.num_layers = 4;
    arch.full_attention_layer_mask = vec![2, 2, 2, 1];
    arch.num_full_kv_heads = 1;
    arch.full_head_dim = 32;
    arch.linear_attention.num_k_heads = 2;
    arch.linear_attention.num_v_heads = 4;
    arch.linear_attention.key_head_dim = 16;
    arch.linear_attention.value_head_dim = 16;
    arch.linear_attention.conv_kernel_size = 4;
    arch.hyper_connections.mult = 2;
    arch.compressed_attention.csa_compress_rate = 4;
    arch.compressed_attention.index_head_dim = 16;
    arch.compressed_attention.index_kv_heads = 1;
    arch.compressed_attention.index_top_k = 8;
    arch.vocab_size = 1000;
    arch
}

/// The 35B stride of one head expert (`mtpLayers`, Q8_0).
const HEAD_STRIDE_35B: u64 = 3_342_336;

#[test]
fn the_35b_terms_match_the_hand_count() {
    let b = qwen4_mtp_draft_bytes(&qwen4_35b(), 3, 64, HEAD_STRIDE_35B, 4096);
    // 1 layer x (2 heads x 256 x 2 B) x (K and V) x 4096.
    assert_eq!(b.head_kv, 8_388_608);
    // raw 4096 x 128 x 2 + pooled 1024 x 128 x 2 + ranks 1024 x 4
    // + selected (512 + 1) x 4 x 4 + 8.
    assert_eq!(b.head_qsa, 1_048_576 + 262_144 + 4_096 + 8_208 + 8);
    // 16 rows x (4 x 2048 x 4 + 2 x 2048) halves x 2 B.
    assert_eq!(b.head_scratch, 1_179_648);
    assert_eq!(b.head_expert_slots, 64 * 3_342_336);
    // 16 x 248,320 x 2 + 16 x 2048 x 2 + (3 + 2) x 248,320 x 2.
    assert_eq!(b.verify_scratch, 7_946_240 + 65_536 + 2_483_200);
    // Per row: 30 x (32 x 128 x 128 x 4 + 3 x 8192 x 2) + 9 x 4 x 2048 x 2.
    assert_eq!(qwen4_row_state_row_bytes(&qwen4_35b()), 64_536_576);
    assert_eq!(b.row_states, 3 * 64_536_576);
    assert_eq!(b.total(), 428_905_496);
    assert_eq!(b.fixed(), b.total() - b.head_kv - b.head_qsa);
}

#[test]
fn the_row_state_term_is_capped_at_four_rows() {
    let row = qwen4_row_state_row_bytes(&qwen4_35b());
    for (depth, rows) in [(1, 1), (2, 2), (4, 4), (5, 4), (15, 4)] {
        let b = qwen4_mtp_draft_bytes(&qwen4_35b(), depth, 64, HEAD_STRIDE_35B, 4096);
        assert_eq!(b.row_states, rows * row, "depth {depth}");
    }
    // 246.2 MiB at the cap, the figure verify.rs's doc quotes.
    assert_eq!(4 * row, 258_146_304);
}

#[test]
fn the_tiny_terms_match_the_hand_count() {
    let b = qwen4_mtp_draft_bytes(&tiny(), 2, 8, 1000, 1024);
    assert_eq!(b.head_kv, (32 * 2 + 32 * 2) * 1024);
    // raw 1024 x 16 x 2 + pooled 256 x 16 x 2 + ranks 256 x 4
    // + selected (8 + 1) x 4 x 4 + 8.
    assert_eq!(b.head_qsa, 32_768 + 8_192 + 1_024 + 144 + 8);
    // 16 x (2 x 2 x 64 + 128 + 128 + 64 + 64) x 2.
    assert_eq!(b.head_scratch, 20_480);
    assert_eq!(b.head_expert_slots, 8_000);
    // 16 x 1000 x 2 + 16 x 64 x 2 + (2 + 2) x 1000 x 2.
    assert_eq!(b.verify_scratch, 32_000 + 2_048 + 8_000);
    // 3 x (4 x 16 x 16 x 4 + 3 x 128 x 2) + 9 x 2 x 64 x 2, two rows.
    assert_eq!(b.row_states, 2 * (3 * (4_096 + 768) + 2_304));
}

/// NemoChonk's head at depth 2, by hand.
#[test]
fn the_mistral_large5_terms_match_the_hand_count() {
    let arch = crate::known_architecture(ModelFamily::MistralLarge5);
    let b = qwen4_mtp_draft_bytes(&arch, 2, 16, 3_342_336, 4096);
    // One K and one V head of 256 halves, and a 128-wide indexer key.
    assert_eq!(
        (b.head_kv, b.head_qsa),
        (2 * 256 * 2 * 4096, 128 * 2 * 4096)
    );
    assert_eq!(b.head_scratch, (16 * 5 + 1) * 3072 * 2);
    assert_eq!(b.head_expert_slots, 16 * 3_342_336);
    let vocab = arch.vocab_size as u64;
    assert_eq!(b.verify_scratch, (3 + 4) * vocab * 2);
    // Per row: 32 x (24 x 64 x 128 x 4 + 3 x 16,896 x 2).
    assert_eq!(b.row_states, 2 * 32 * (786_432 + 101_376));
    // No cap: a verify of 8 keeps 7 states.
    let deep = qwen4_mtp_draft_bytes(&arch, 7, 16, 3_342_336, 4096);
    assert_eq!(deep.row_states, 7 * 32 * (786_432 + 101_376));
}

#[test]
fn no_depth_or_another_family_costs_nothing() {
    assert_eq!(
        qwen4_mtp_draft_bytes(&qwen4_35b(), 0, 64, HEAD_STRIDE_35B, 4096),
        Qwen4MtpBytes::default()
    );
    let mut other = qwen4_35b();
    other.family = ModelFamily::QwenGdnMoe;
    assert_eq!(
        qwen4_mtp_draft_bytes(&other, 3, 64, HEAD_STRIDE_35B, 4096),
        Qwen4MtpBytes::default()
    );
}

/// The head's KV and QSA are what the trunk's own estimate prices for one
/// more full-attention layer, minus the shared score buffer.
#[test]
fn the_head_rows_are_one_more_full_layer() {
    let arch = qwen4_35b();
    for context in [1024u32, 4096, 65_536] {
        let head = qwen4_mtp_head_arch(&arch);
        let (kv, qsa) = qwen4_mtp_head_context_bytes(&arch, context);
        let (_, scores) = qsa_indexer_terms(&head, context as u64).unwrap();
        assert_eq!(
            kv + qsa + scores,
            kv_bytes_for_context_with(&head, context, KvQuant::Off)
        );
    }
}

fn request() -> Qwen4MtpRequest {
    Qwen4MtpRequest {
        depth: 3,
        expert_slots: 64,
        head_expert_stride: HEAD_STRIDE_35B,
    }
}

fn committed() -> CommittedBytes {
    CommittedBytes {
        resident: 3 * GIB,
        slot_cache: 8 * GIB,
        mapped_experts: 0,
    }
}

/// Physical memory at which `Fixed(context)` with the drafter needs exactly
/// what the default (relaxed, 4 GiB reserve) guard makes available.
fn exact_physical(arch: &ArchConfig, context: u32) -> u64 {
    let b = qwen4_mtp_draft_bytes(arch, 3, 64, HEAD_STRIDE_35B, context);
    let kv = kv_bytes_for_context_with(arch, context, KvQuant::Off) + b.head_kv + b.head_qsa;
    committed().total() + b.fixed() + LoadPolicy::default().guard.budget().reserve_bytes + kv
}

fn resolve_fixed(physical: u64, context: u32) -> Result<Qwen4MtpPlan, ContextRefused> {
    resolve_max_context_with_qwen4_mtp(
        MaxContext::Fixed(context),
        &qwen4_35b(),
        Some(1 << 20),
        4096,
        physical,
        committed(),
        &LoadPolicy::default(),
        KvQuant::Off,
        request(),
    )
}

#[test]
fn a_fixed_window_fits_at_the_exact_budget_and_is_refused_one_byte_below() {
    let arch = qwen4_35b();
    let context = 65_536;
    let physical = exact_physical(&arch, context);
    let plan = resolve_fixed(physical, context).expect("fits at the exact budget");
    assert_eq!(plan.plan.resolved, context);
    assert_eq!(
        plan.mtp,
        qwen4_mtp_draft_bytes(&arch, 3, 64, HEAD_STRIDE_35B, context)
    );
    assert_eq!(
        plan.plan.kv_bytes,
        kv_bytes_for_context_with(&arch, context, KvQuant::Off)
            + plan.mtp.head_kv
            + plan.mtp.head_qsa
    );
    assert_eq!(
        plan.committed.slot_cache,
        committed().slot_cache + plan.mtp.fixed()
    );
    assert_eq!(plan.committed.resident, committed().resident);

    let Err(ContextRefused::Qwen4Mtp(refused)) = resolve_fixed(physical - 1, context) else {
        panic!("one byte short must be refused naming the drafter");
    };
    assert!(refused.fits_without, "the trunk alone fits there");
    assert_eq!(refused.depth, 3);
    assert!(matches!(refused.refused, ContextRefused::TooLarge(_)));
    let message = ContextRefused::Qwen4Mtp(refused.clone()).to_string();
    assert!(message.contains("MTP drafter at depth 3"), "{message}");
    assert!(message.contains("head expert slots 204.0 MiB"), "{message}");
    assert!(
        message.contains("Without speculative drafting"),
        "{message}"
    );
    // The trunk-only resolver still admits the same request.
    assert!(resolve_max_context_with(
        MaxContext::Fixed(context),
        &arch,
        Some(1 << 20),
        4096,
        physical - 1,
        committed(),
        &LoadPolicy::default(),
        KvQuant::Off,
    )
    .is_ok());
}

/// `Auto` sizes a window that holds the head's rows too: never larger than
/// the trunk-only window, and whatever it picks fits the comfortable share.
#[test]
fn auto_shrinks_to_hold_the_head() {
    let arch = qwen4_35b();
    let physical = 36 * GIB;
    let policy = LoadPolicy::default();
    let trunk = resolve_max_context_with(
        MaxContext::Auto,
        &arch,
        Some(1 << 20),
        4096,
        physical,
        committed(),
        &policy,
        KvQuant::Off,
    )
    .unwrap();
    let with = resolve_max_context_with_qwen4_mtp(
        MaxContext::Auto,
        &arch,
        Some(1 << 20),
        4096,
        physical,
        committed(),
        &policy,
        KvQuant::Off,
        request(),
    )
    .unwrap();
    assert!(
        with.plan.resolved < trunk.resolved,
        "{} vs {}",
        with.plan.resolved,
        trunk.resolved
    );
    let available = policy.guard.available(physical, with.committed.total());
    let comfortable = (available as f64 * policy.guard.budget().budget_fraction) as u64;
    assert!(with.plan.kv_bytes <= comfortable);
}

/// The fit's largest window with the head counted: the fixed terms come off
/// the budget and the head's rows join the per-token cost, so at the window
/// it returns the trunk KV plus the head's whole draft bytes fit, and one
/// granule more does not. Depth 0 is the trunk-only answer exactly.
#[test]
fn largest_context_with_the_head_holds_the_head() {
    let arch = qwen4_35b();
    let budget = 2 * GIB;
    let req = request();
    let trunk = crate::largest_context_within_with(&arch, budget, KvQuant::Off);
    let with = largest_context_within_with_qwen4_mtp(&arch, budget, KvQuant::Off, req);
    assert!(with > 0 && with < trunk, "{with} vs {trunk}");
    let cost = |context: u32| {
        kv_bytes_for_context_with(&arch, context, KvQuant::Off).saturating_add(
            qwen4_mtp_draft_bytes(
                &arch,
                req.depth,
                req.expert_slots,
                req.head_expert_stride,
                context,
            )
            .total(),
        )
    };
    assert!(cost(with) <= budget);
    assert!(cost(with + crate::context_policy::CONTEXT_GRANULARITY) > budget);
    let off = Qwen4MtpRequest { depth: 0, ..req };
    assert_eq!(
        largest_context_within_with_qwen4_mtp(&arch, budget, KvQuant::Off, off),
        trunk
    );
}
