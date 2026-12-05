//! `NgramTableLayout`'s arithmetic and its refusals.
//!
//! Every refusal below is a shape some reader strides by. A header is install
//! metadata written by the same walk being changed, so trusting it is trusting
//! the thing under test -- and each of these failures produces a WRONG ROW
//! rather than an error if it is merely believed.

use super::*;

/// The REAL table, from `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`.
///
/// Its numbers are the published ones rather than convenient round figures,
/// because `rows_per_shard` 2,500,012 is what makes the shard/row arithmetic
/// non-trivial: a fixture at a power of two would agree with a wrong
/// implementation on every id that happened to be aligned.
fn real() -> NgramTableLayout {
    let heads = 16;
    // The published primes: the nth prime after 19,999,999 for each head.
    // Values are illustrative of the SHAPE (16 near-20M primes, offsets that
    // partition), not transcribed, because the arithmetic under test is the
    // partition and not the primes themselves.
    let mut head_vocab_sizes = Vec::new();
    let mut head_offsets = Vec::new();
    let mut total = 0i64;
    for h in 0..heads {
        let size = 20_000_003 + h * 2;
        head_vocab_sizes.push(size);
        head_offsets.push(total);
        total += size;
    }
    NgramTableLayout {
        version: NgramTableLayout::VERSION,
        rows: 2_500_012 * 128,
        rows_per_shard: 2_500_012,
        shards: 128,
        head_dim: 160,
        group_size: 32,
        bits: 4,
        record_bytes: 100,
        weight_bytes: 80,
        scale_bytes: 10,
        bias_bytes: 10,
        companion_dtype: "bf16".to_string(),
        ggml_type: None,
        layer_index: 1,
        multipliers: vec![1, 3, 5],
        head_vocab_sizes,
        head_offsets,
    }
}

fn iq4_nl() -> NgramTableLayout {
    let mut layout = real();
    layout.version = NgramTableLayout::VERSION;
    layout.record_bytes = 90;
    layout.weight_bytes = 90;
    layout.scale_bytes = 0;
    layout.bias_bytes = 0;
    layout.companion_dtype = "inline".to_string();
    layout.ggml_type = Some("iq4_nl".to_string());
    layout
}

#[test]
fn the_real_tables_shape_validates_and_its_arithmetic_matches_the_checkpoint() {
    let l = real();
    l.validate().expect("the published shape must validate");

    assert_eq!(l.rows, 320_001_536, "128 shards of 2,500,012");
    assert_eq!(l.groups_per_row(), 5, "160 values in groups of 32");
    // **BYTE-NEUTRAL WITH THE SOURCE PLANES**, which is what says the
    // interleave costs nothing. 32,000,153,600 is the measured size of the
    // three source tensors summed over all 128 shards.
    assert_eq!(l.blob_bytes(), Some(32_000_153_600));
    assert_eq!(l.record_bytes, 100, "80 weight + 10 scales + 10 biases");
}

#[test]
fn gguf_iq4_nl_rows_validate_without_affine_companion_planes() {
    let layout = iq4_nl();
    layout.validate().expect("IQ4_NL PLE rows validate");
    assert_eq!(layout.record_bytes, 90, "five 32-element blocks per row");
    assert_eq!(layout.blob_bytes(), Some(28_800_138_240));
    assert_eq!(layout.row_offset(2_500_012), Some(225_001_080));

    let mut wrong_width = layout.clone();
    wrong_width.weight_bytes = 100;
    wrong_width.record_bytes = 100;
    let err = wrong_width
        .validate()
        .expect_err("wrong IQ4_NL width is refused");
    assert!(format!("{err:?}").contains("weight_bytes"), "{err:?}");

    let mut fake_companions = layout;
    fake_companions.scale_bytes = 10;
    fake_companions.record_bytes = 100;
    let err = fake_companions
        .validate()
        .expect_err("IQ4_NL rows cannot declare affine companion planes");
    assert!(format!("{err:?}").contains("requires 0/0"), "{err:?}");
}

#[test]
fn version_one_affine_rows_remain_readable_after_the_format_extension() {
    let mut legacy = real();
    legacy.version = 1;
    legacy
        .validate()
        .expect("existing version-one installs remain readable");
}

/// The offset mapping is LINEAR in the global row id: the shard boundary never
/// enters the arithmetic, because the writer concatenated the shards in id
/// order to remove it.
#[test]
fn a_row_offset_is_linear_and_the_last_row_ends_exactly_at_the_blob() {
    let l = real();
    assert_eq!(l.row_offset(0), Some(0));
    assert_eq!(l.row_offset(1), Some(100));
    // The first row of shard 1, which a reader that kept the shard split
    // would place differently.
    assert_eq!(l.row_offset(2_500_012), Some(250_001_200));
    // The last row ends exactly at the blob's end, with no slack. A layout
    // that padded records or shards would fail this.
    let last = l.rows - 1;
    assert_eq!(
        l.row_offset(last).unwrap() + l.record_bytes,
        l.blob_bytes().unwrap()
    );
}

/// Past the end is `None` rather than a wrapped or clamped offset.
///
/// A hash whose modulus is wrong produces an out-of-range id, and clamping it
/// would read a real row and return plausible values for a token that never
/// mapped there -- the exact failure the int64 buffers are carried to prevent,
/// arriving one layer down.
#[test]
fn a_row_id_past_the_table_is_refused_rather_than_wrapped() {
    let l = real();
    assert_eq!(l.row_offset(l.rows), None);
    assert_eq!(l.row_offset(u64::MAX), None);
}

#[test]
fn a_derived_plane_width_that_disagrees_with_the_shape_is_refused() {
    // `weight_bytes` must be exactly `head_dim * bits / 8`. A wrong value here
    // is a record stride that reads plausible bytes from the wrong place.
    let mut l = real();
    l.weight_bytes = 84;
    l.record_bytes = 104;
    let err = l.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("weight_bytes"), "{err:?}");

    // The companions must be one bf16 per group, both of them.
    let mut l = real();
    l.scale_bytes = 8;
    l.record_bytes = 98;
    l.validate().expect_err("a short scale plane is refused");

    let mut l = real();
    l.bias_bytes = 12;
    l.record_bytes = 102;
    l.validate().expect_err("a long bias plane is refused");
}

/// `record_bytes` must be the sum of its three planes.
///
/// Checked separately from the plane widths because it is the field a READER
/// strides by: the planes could each be right while the stride was not, which
/// walks off the row by a constant amount that grows with the id.
#[test]
fn a_record_stride_that_is_not_the_sum_of_its_planes_is_refused() {
    let mut l = real();
    l.record_bytes = 128;
    let err = l.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("record_bytes"), "{err:?}");
}

/// **THE COMPANION DTYPE IS THE AXIS THAT FAILS SILENTLY.**
///
/// FP16 and BF16 are the same width, so a wrong reading passes every length
/// check here and decodes the scales as values orders of magnitude off --
/// `crates/repack` Gotcha 9's measured case, 0.0271 read as 1.7e-16. It is
/// refused by name rather than accepted and interpreted.
#[test]
fn an_fp16_companion_plane_is_refused_rather_than_read_as_bf16() {
    let mut l = real();
    l.companion_dtype = "fp16".to_string();
    let err = l.validate().expect_err("refused");
    let msg = format!("{err:?}");
    assert!(msg.contains("fp16"), "{msg}");
    assert!(
        msg.contains("same width"),
        "the refusal should say why it is not merely unsupported: {msg}"
    );
}

#[test]
fn a_shape_with_a_ragged_group_is_refused() {
    let mut l = real();
    l.head_dim = 161;
    l.validate()
        .expect_err("161 values is not a whole number of 32-value groups");
}

#[test]
fn the_row_count_must_be_the_shards_times_their_height() {
    let mut l = real();
    l.rows += 1;
    let err = l.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("rows"), "{err:?}");
}

/// The hash heads must fit INSIDE the table.
///
/// Under is legal and normal: the concatenated head sizes are padded up to
/// `make_ngram_vocab_size_divisible_by` and then split into equal shards, so
/// the last rows are real and unaddressed. Over would index past the blob.
#[test]
fn the_hash_heads_may_underfill_the_table_but_never_overrun_it() {
    let l = real();
    let used: i64 = l.head_vocab_sizes.iter().sum();
    assert!(
        (used as u64) < l.rows,
        "the real table is padded, so the heads underfill it"
    );
    l.validate().expect("underfilling is legal");

    let mut over = real();
    let last = over.head_offsets.len() - 1;
    over.head_offsets[last] = over.rows as i64;
    let err = over.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("address"), "{err:?}");
}

/// A negative offset would otherwise reach `ple_ngram_rows`'s `as u64` cast
/// unchecked and wrap into a huge row index rather than erroring.
#[test]
fn a_negative_head_offset_is_refused() {
    let mut l = real();
    l.head_offsets[0] = -1;
    let err = l.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("negative"), "{err:?}");
}

/// The `used` check above examines only the LAST offset, which is sound
/// only because the array is ASCENDING; a non-ascending array could hide a
/// too-large offset anywhere but the end.
#[test]
fn a_non_ascending_head_offsets_array_is_refused() {
    let mut l = real();
    let last = l.head_offsets.len() - 1;
    l.head_offsets.swap(0, last);
    // Swapping two DISTINCT elements of a strictly increasing array breaks
    // the ordering; guard against a degenerate fixture where that would not
    // hold.
    assert_ne!(l.head_offsets[0], l.head_offsets[last]);
    let err = l.validate().expect_err("refused");
    assert!(format!("{err:?}").contains("ascending"), "{err:?}");
}

/// `multipliers` is one per context shift and the other two are one per HEAD,
/// so they are different lengths by construction.
///
/// Pinned because the obvious validation -- requiring all three to agree --
/// would refuse every real table, and would look reasonable to anyone who had
/// not counted.
#[test]
fn the_three_hashing_buffers_are_not_all_the_same_length() {
    let l = real();
    assert_eq!(
        l.multipliers.len(),
        3,
        "one per context shift, 0..ngram_size"
    );
    assert_eq!(l.head_vocab_sizes.len(), 16, "one per hash head");
    assert_eq!(l.head_offsets.len(), l.head_vocab_sizes.len());
    l.validate().expect("differing lengths are correct here");

    // The two that MUST agree.
    let mut l = real();
    l.head_offsets.pop();
    l.validate()
        .expect_err("a head without an offset is refused");
}

#[test]
fn an_absent_table_reads_as_none_rather_than_an_error() {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-ngram-absent-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    assert_eq!(
        load_ngram_table_layout(&dir).expect("an install with no table is not an error"),
        None,
        "every other family, and every qwen4_exp install written before this"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The reference builds every multiplier as `2h + 1` with `h` non-negative,
/// so a real one is a positive odd number. A negative multiplier times a
/// non-negative token id is a negative hash term, and the XOR of those can set
/// the sign bit, which `ple_ngram_rows` then casts to `u64`: a different row
/// on every token, with no error.
#[test]
fn a_non_positive_multiplier_is_refused() {
    for bad in [0i64, -1, i64::MIN] {
        let mut l = real();
        l.multipliers[1] = bad;
        let err = l.validate().expect_err("refused");
        assert!(format!("{err:?}").contains("multiplier"), "{bad}: {err:?}");
    }
}

/// A header that validates can still carry a multiplier large enough that
/// `token * multiplier` overflows i64 for an ordinary in-vocab token, and
/// `ple_ngram_rows` panics on that every decode step. Pinned end to end:
/// the layout passes `validate()` (which knows no vocabulary), the hash
/// really does panic for the largest token, and `check_hash_bound` is what
/// refuses it at load time.
#[test]
fn a_multiplier_that_overflows_the_hash_is_refused_by_the_hash_bound() {
    let max_token = 248_319i64; // qwen4_exp vocab_size 248,320, minus one.
    let mut l = real();
    l.multipliers = vec![1, i64::MAX / 2, 5];
    l.validate()
        .expect("validate() alone cannot see the vocabulary");

    let hashed = std::panic::catch_unwind(|| {
        crate::ple_ngram_rows(
            &[max_token, max_token, max_token],
            8,
            &l.multipliers,
            &l.head_vocab_sizes,
            &l.head_offsets,
        )
    });
    assert!(hashed.is_err(), "the per-token hash overflows and panics");

    let err = l.check_hash_bound(max_token).expect_err("refused");
    assert!(format!("{err:?}").contains("overflow"), "{err:?}");
}

/// The checkpoint's own frozen multipliers against its own vocabulary must
/// pass: (248,320 - 1) * 23,703,573,157,769 is about 5.9e18, under 2^63.
/// A bound that refused this would refuse the only real table.
#[test]
fn the_real_multipliers_pass_the_hash_bound() {
    let mut l = real();
    l.multipliers = vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
    l.validate().expect("real multipliers validate");
    l.check_hash_bound(248_319).expect("real multipliers fit");
    // EOS (248,044) sits inside the vocabulary, so the same bound covers it.
    l.check_hash_bound(248_044).expect("eos fits");
}

/// An inline layout for `name` at the real 160-value row width.
fn inline(name: &str) -> NgramTableLayout {
    let row_type = ngram_inline_row_type(name).expect("listed inline row type");
    let weight = 160 / row_type.block_elements * row_type.block_bytes;
    let mut layout = iq4_nl();
    layout.ggml_type = Some(name.to_string());
    layout.group_size = row_type.block_elements;
    layout.bits = row_type.bits;
    layout.weight_bytes = weight;
    layout.record_bytes = weight;
    layout
}

#[test]
fn every_inline_row_type_unsloth_ships_validates_at_its_own_width() {
    // Record widths for a 160-value row, from ggml's block sizes: these are
    // what the four PLE table types in unsloth's Qwen4-35B-A3B files need.
    for (name, record) in [("iq4_nl", 90), ("q5_1", 120), ("q8_0", 170), ("bf16", 320)] {
        let layout = inline(name);
        assert_eq!(layout.record_bytes, record, "{name}");
        layout
            .validate()
            .unwrap_or_else(|e| panic!("{name} rows validate: {e:?}"));
    }
    for name in ["q4_0", "q4_1", "q5_0", "f16", "f32"] {
        inline(name)
            .validate()
            .unwrap_or_else(|e| panic!("{name} rows validate: {e:?}"));
    }
}

#[test]
fn inline_rows_refuse_another_types_width_group_or_bits() {
    // Q5_1 rows sized as IQ4_NL: the row stride would land mid-block.
    let mut wrong_width = inline("q5_1");
    wrong_width.weight_bytes = 90;
    wrong_width.record_bytes = 90;
    let err = wrong_width.validate().expect_err("IQ4_NL width under Q5_1");
    assert!(format!("{err:?}").contains("weight_bytes"), "{err:?}");

    // BF16 rows declared in 32-value groups.
    let mut wrong_group = inline("bf16");
    wrong_group.group_size = 32;
    let err = wrong_group.validate().expect_err("BF16 has 1-value blocks");
    assert!(format!("{err:?}").contains("blocks cover 1"), "{err:?}");

    let mut wrong_bits = inline("q8_0");
    wrong_bits.bits = 4;
    let err = wrong_bits.validate().expect_err("Q8_0 rows are 8-bit");
    assert!(format!("{err:?}").contains("8-bit"), "{err:?}");

    // A 256-value superblock type has no row decoder: 160 is not a multiple.
    let mut k_quant = inline("q8_0");
    k_quant.ggml_type = Some("q4_k".to_string());
    let err = k_quant.validate().expect_err("Q4_K rows are refused");
    assert!(format!("{err:?}").contains("no row decoder"), "{err:?}");
}

/// Affine rows take the MLX widths `compute::dequant_ngram_row_bits` reads
/// (the oQ conversions ship 5-bit shards) and nothing else.
#[test]
fn affine_rows_take_mlx_widths_only() {
    for bits in [2u64, 3, 4, 5, 6, 8] {
        let mut layout = real();
        layout.bits = bits;
        layout.weight_bytes = layout.head_dim * bits / 8;
        layout.record_bytes = layout.weight_bytes + layout.scale_bytes + layout.bias_bytes;
        layout
            .validate()
            .unwrap_or_else(|e| panic!("{bits}-bit affine rows validate: {e:?}"));
    }
    let mut layout = real();
    layout.bits = 7;
    let err = layout
        .validate()
        .expect_err("7-bit affine rows are refused");
    assert!(format!("{err:?}").contains("no dequantizer"), "{err:?}");
}
