#![cfg(target_os = "macos")]
//! Parity for the K-quant arms of the batched routed-expert pair
//! (`moe_prefill_batch_gguf.metal`'s `MOE_PREFILL_KQUANT_PAIR`), built for
//! unsloth's Qwen4-35B-A3B UD-Q4_K_XL, whose routed layers are
//! Q4_K/Q4_K/Q5_K, Q5_K/Q5_K/Q6_K and Q4_K/Q4_K/Q6_K (gate/up/down).
//!
//! **The bar is BIT-IDENTITY with the decode pair run once per token**
//! (`moe_phase1_gate_up_act_{q4_k,q5_k}`, `moe_phase2_down_reduce_k8_{q5_k,
//! q6_k}` and the Q5_K k10), as `moe_prefill_batch_gguf_parity.rs` holds for
//! MXFP4. The row dots themselves are held to the CPU reference by
//! `moe_gguf_parity.rs` and the per-type GEMV tests; what only this file can
//! see is whether BATCHING preserves the decode pair's bits: the token axis
//! in `x`, `acts` and the residual seed, the route list, the wide binding,
//! and the rank-ordered reduce.
//!
//! The expert bytes are SYNTHETIC: random payload with small fixed f16
//! super-scales. No Q5_K quantizer exists in this port, and bit-identity
//! between two GPU paths over the same bytes does not need meaningful
//! weights, only finite ones. The scales are chosen so gate * up * down
//! stays well inside f16 at D=2048.
//!
//! **Hand mutation-checked 2026-12-04, five kernel edits, each asserted to
//! apply, and which cases each reddens:**
//!
//!  - reversing phase 2's rank-order reduce: Q5/Q6 and Q4/Q6 at the real
//!    shape, the full-width case and the gelu case; NOT Q4/Q5 at the real
//!    shape or the top-10 case, whose sums round identically reversed. Keep
//!    all three real-shape cases: together they are the order sentinel;
//!  - dropping the token stride from phase 1's `acts` index, dropping the
//!    token row from the residual seed, and reading `x` without the token
//!    row: every multi-token parity case (six);
//!  - running Q5_K rows through the Q4_K row dot: exactly the four cases
//!    with a Q5_K phase.

use half::f16;
use metal::Buffer;
use turbospark_gpu::{
    bind_routed_blobs_wide_kquant, encode_moe_phase1_ext, encode_moe_phase1_q4_k,
    encode_moe_phase2_ext, encode_moe_phase2_q4_k, encode_moe_phase2_q6_k,
    encode_moe_prefill_grouped_phase1_kquant, encode_moe_prefill_grouped_phase2_kquant,
    encode_moe_prefill_grouped_reduce, encode_moe_prefill_grouped_tensorop_phase1_kquant,
    encode_moe_prefill_grouped_tensorop_phase2_kquant, encode_moe_prefill_phase1_kquant,
    encode_moe_prefill_phase2_fused_wide_kquant, group_routes_with, grouped_tensorop_available,
    new_routed_blobs_wide_kquant, GroupedRoutes, KquantPrefillType, MetalContext, MoeExpertOffsets,
    MoeExtType, MoeGroupChunk, MoePrefillRoute, RoutedBlobsBuffer, RoutedBlobsGroupedBuffer,
    GROUPED_MMA_PAIRS, GROUPED_PAIRS, MAX_STREAMED_EXPERTS,
};

use KquantPrefillType::{Q4K, Q5K, Q6K};

/// Which grouped pair a run takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupedArm {
    /// Bit-identical to the decode pair.
    Exact,
    /// FP32 `simdgroup_matrix`, KL-bounded.
    Mma,
    /// FP16 operands on Metal 4 `matmul2d` (`docs/designs/tensor-ops.md`).
    TensorOp,
}

fn block_bytes(kind: KquantPrefillType) -> usize {
    match kind {
        Q4K => 144,
        Q5K => 176,
        Q6K => 210,
    }
}

/// One synthetic superblock row of `cols` elements. Random payload, then the
/// f16 super-scale(s) overwritten with small powers of two so every weight
/// is finite and modest: Q4_K/Q5_K carry `d` and `dmin` at bytes 0..4,
/// Q6_K carries `d` at bytes 208..210.
fn kquant_row(kind: KquantPrefillType, cols: usize, seed: u64) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut byte = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u8
    };
    let bb = block_bytes(kind);
    let mut out = Vec::with_capacity(cols / 256 * bb);
    for _ in 0..cols / 256 {
        let mut block: Vec<u8> = (0..bb).map(|_| byte()).collect();
        match kind {
            Q4K | Q5K => {
                block[0..2].copy_from_slice(&f16::from_f32(1.0 / 4096.0).to_bits().to_le_bytes());
                block[2..4].copy_from_slice(&f16::from_f32(1.0 / 8192.0).to_bits().to_le_bytes());
            }
            Q6K => {
                block[208..210]
                    .copy_from_slice(&f16::from_f32(1.0 / 4096.0).to_bits().to_le_bytes());
            }
        }
        out.extend_from_slice(&block);
    }
    out
}

fn to_le(v: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    out
}

fn read_f16_bits(buffer: &Buffer, n: usize) -> Vec<u16> {
    let ptr = buffer.contents() as *const u16;
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

struct Fixture {
    context: MetalContext,
    blobs: Vec<Buffer>,
    offsets: MoeExpertOffsets,
    x: Vec<f16>,
    routes: Vec<MoePrefillRoute>,
    weights: Vec<f32>,
    residual: Vec<f16>,
    d: usize,
    f: usize,
    top_k: usize,
    tokens: usize,
    gate_up: KquantPrefillType,
    down: KquantPrefillType,
    use_silu: bool,
    /// GPU busy time of the last grouped pass (three dispatches, no host
    /// work), for the ignored bench at the end of this file.
    last_grouped_gpu_s: f64,
}

impl Fixture {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gate_up: KquantPrefillType,
        down: KquantPrefillType,
        d: usize,
        f: usize,
        top_k: usize,
        tokens: usize,
        experts: usize,
        use_silu: bool,
    ) -> Self {
        let context = MetalContext::new().expect("Metal device");
        let mut blobs = Vec::new();
        let mut offsets = None;
        for e in 0..experts {
            let seed = 7000 + 131 * e as u64;
            let mut blob = Vec::new();
            let mut push_rows = |kind, rows: usize, cols: usize, s: u64| -> u32 {
                let at = blob.len() as u32;
                for r in 0..rows {
                    blob.extend_from_slice(&kquant_row(kind, cols, s + r as u64 * 97));
                }
                at
            };
            let gate_w = push_rows(gate_up, f, d, seed + 1);
            let up_w = push_rows(gate_up, f, d, seed + 2);
            let down_w = push_rows(down, d, f, seed + 3);
            offsets.get_or_insert(MoeExpertOffsets {
                gate_w,
                gate_s: 0,
                gate_b: 0,
                up_w,
                up_s: 0,
                up_b: 0,
                down_w,
                down_s: 0,
                down_b: 0,
            });
            blobs.push(context.new_buffer_with_data(&blob));
        }

        let x: Vec<f16> = (0..tokens * d)
            .map(|i| f16::from_f32(((i as f32) * 0.173).sin() * 0.8))
            .collect();
        // A NONZERO residual, so a seed read at the wrong token row shows.
        // The qwen4 driver binds zeros; the kernel's indexing must not care.
        let residual: Vec<f16> = (0..tokens * d)
            .map(|i| f16::from_f32(((i as f32) * 0.311).cos() * 0.25))
            .collect();
        let mut routes = Vec::new();
        let mut weights = Vec::new();
        for t in 0..tokens {
            for r in 0..top_k {
                // Distinct experts per token, ragged across tokens.
                let expert = (t * 3 + r * 5) % experts;
                routes.push(MoePrefillRoute {
                    token: t as u32,
                    rank: r as u32,
                    slot: expert as u32,
                });
                weights.push(0.03 + 0.07 * (((t * top_k + r) % 9) as f32));
            }
        }
        Self {
            context,
            blobs,
            offsets: offsets.unwrap(),
            x,
            routes,
            weights,
            residual,
            d,
            f,
            top_k,
            tokens,
            gate_up,
            down,
            use_silu,
            last_grouped_gpu_s: 0.0,
        }
    }

    /// The ORACLE: the decode pair, once per token, blobs bound in router
    /// ranking order exactly as the per-token routed loop binds them.
    fn decode_pair_sequential(&mut self) -> (Vec<u16>, Vec<u16>) {
        let (d, f, top_k, tokens, silu) = (self.d, self.f, self.top_k, self.tokens, self.use_silu);
        let mut acts_bits = vec![0u16; tokens * top_k * f];
        let mut y_bits = vec![0u16; tokens * d];

        let x_buf = self.context.new_buffer_with_data(&to_le(&self.x));
        // Zero-filled: the k8 phase 2 reduces all eight slots, so padded
        // rows must be finite (crates/gpu Gotcha 3).
        let acts_buf = self
            .context
            .new_buffer_with_data(&vec![0u8; MAX_STREAMED_EXPERTS * f * 2]);
        let residual_buf = self.context.new_buffer_with_data(&to_le(&self.residual));
        let y_buf = self.context.new_output_buffer((d * 2) as u64);
        let routed = RoutedBlobsBuffer::new(&mut self.context, silu).expect("arg buffer");

        for t in 0..tokens {
            let row: Vec<(usize, f32)> = (0..top_k)
                .map(|r| {
                    let route = self.routes[t * top_k + r];
                    (route.slot as usize, self.weights[t * top_k + r])
                })
                .collect();
            let mut routing16 = vec![f16::from_f32(0.0); MAX_STREAMED_EXPERTS];
            for (slot, &(_, w)) in row.iter().enumerate() {
                routing16[slot] = f16::from_f32(w);
            }
            let routing_buf = self.context.new_buffer_with_data(&to_le(&routing16));
            let blob_refs: Vec<(&Buffer, u64)> =
                row.iter().map(|&(e, _)| (&self.blobs[e], 0u64)).collect();
            routed
                .bind(&mut self.context, silu, &blob_refs)
                .expect("bind blobs");

            let pass = self.context.begin_pass();
            for &(e, _) in &row {
                pass.use_read_buffer(&self.blobs[e]);
            }
            let x_at = (&x_buf, (t * d * 2) as u64);
            match self.gate_up {
                Q4K => encode_moe_phase1_q4_k(
                    &mut self.context,
                    &pass,
                    &routed,
                    &self.offsets,
                    x_at,
                    (&acts_buf, 0),
                    d as u32,
                    f as u32,
                    top_k as u32,
                    silu,
                ),
                Q5K => encode_moe_phase1_ext(
                    &mut self.context,
                    &pass,
                    MoeExtType::Q5K,
                    &routed,
                    &self.offsets,
                    x_at,
                    (&acts_buf, 0),
                    d as u32,
                    f as u32,
                    top_k as u32,
                    silu,
                ),
                Q6K => panic!("no Q6_K decode phase 1 exists to be the oracle"),
            }
            .expect("decode phase1");
            let residual_at = (&residual_buf, (t * d * 2) as u64);
            match self.down {
                Q5K => encode_moe_phase2_ext(
                    &mut self.context,
                    &pass,
                    MoeExtType::Q5K,
                    &routed,
                    &self.offsets,
                    (&acts_buf, 0),
                    (&routing_buf, 0),
                    residual_at,
                    (&y_buf, 0),
                    d as u32,
                    f as u32,
                    top_k as u32,
                    silu,
                ),
                Q6K => encode_moe_phase2_q6_k(
                    &mut self.context,
                    &pass,
                    &routed,
                    &self.offsets,
                    (&acts_buf, 0),
                    (&routing_buf, 0),
                    residual_at,
                    (&y_buf, 0),
                    d as u32,
                    f as u32,
                    top_k as u32,
                    silu,
                ),
                Q4K => encode_moe_phase2_q4_k(
                    &mut self.context,
                    &pass,
                    &routed,
                    &self.offsets,
                    (&acts_buf, 0),
                    (&routing_buf, 0),
                    residual_at,
                    (&y_buf, 0),
                    d as u32,
                    f as u32,
                    top_k as u32,
                    silu,
                ),
            }
            .expect("decode phase2");
            pass.commit_and_wait();

            acts_bits[t * top_k * f..(t + 1) * top_k * f]
                .copy_from_slice(&read_f16_bits(&acts_buf, MAX_STREAMED_EXPERTS * f)[..top_k * f]);
            y_bits[t * d..(t + 1) * d].copy_from_slice(&read_f16_bits(&y_buf, d));
        }
        (acts_bits, y_bits)
    }

    /// The batched pair over the whole route list, one dispatch per kernel.
    fn batched_pair(
        &mut self,
        weights_override: Option<Vec<f32>>,
        route_count_override: Option<usize>,
    ) -> (Vec<u16>, Vec<u16>) {
        let (d, f, top_k, tokens, silu) = (self.d, self.f, self.top_k, self.tokens, self.use_silu);
        let weights = weights_override.unwrap_or_else(|| self.weights.clone());
        let route_count = route_count_override.unwrap_or(self.routes.len());

        let x_buf = self.context.new_buffer_with_data(&to_le(&self.x));
        let acts_buf = self
            .context
            .new_buffer_with_data(&vec![0u8; tokens * top_k * f * 2]);
        let y_buf = self.context.new_output_buffer((tokens * d * 2) as u64);
        let routing16: Vec<f16> = weights.iter().map(|&w| f16::from_f32(w)).collect();
        let routing_buf = self.context.new_buffer_with_data(&to_le(&routing16));
        let routes_buf = self
            .context
            .new_buffer_with_data(&MoePrefillRoute::bytes(&self.routes));
        let residual_buf = self.context.new_buffer_with_data(&to_le(&self.residual));

        let routed = new_routed_blobs_wide_kquant(&mut self.context, silu).expect("arg buffer");
        let blob_refs: Vec<(&Buffer, u64)> = self.blobs.iter().map(|b| (b, 0u64)).collect();
        bind_routed_blobs_wide_kquant(&routed, &mut self.context, silu, &blob_refs)
            .expect("bind blobs");

        let pass = self.context.begin_pass();
        for blob in &self.blobs {
            pass.use_read_buffer(blob);
        }
        encode_moe_prefill_phase1_kquant(
            &mut self.context,
            &pass,
            self.gate_up,
            &routed,
            &self.offsets,
            (&x_buf, 0),
            (&acts_buf, 0),
            (&routes_buf, 0),
            d as u32,
            f as u32,
            top_k as u32,
            route_count as u32,
            silu,
        )
        .expect("batched phase1");
        encode_moe_prefill_phase2_fused_wide_kquant(
            &mut self.context,
            &pass,
            self.down,
            &routed,
            &self.offsets,
            (&acts_buf, 0),
            (&routing_buf, 0),
            (&routes_buf, 0),
            (&residual_buf, 0),
            (&y_buf, 0),
            d as u32,
            f as u32,
            top_k as u32,
            tokens as u32,
            silu,
        )
        .expect("batched phase2");
        pass.commit_and_wait();

        (
            read_f16_bits(&acts_buf, tokens * top_k * f),
            read_f16_bits(&y_buf, tokens * d),
        )
    }
}

impl Fixture {
    /// Many tokens over few experts, so most experts carry more than one
    /// chunk of `GROUPED_PAIRS` pairs. Each token still routes to `top_k`
    /// distinct experts, as the router guarantees.
    fn crowded(
        gate_up: KquantPrefillType,
        down: KquantPrefillType,
        d: usize,
        f: usize,
        top_k: usize,
        tokens: usize,
        experts: usize,
    ) -> Self {
        let mut fixture = Self::new(gate_up, down, d, f, top_k, tokens, experts, true);
        for t in 0..tokens {
            for r in 0..top_k {
                fixture.routes[t * top_k + r].slot = ((t + r) % experts) as u32;
            }
        }
        fixture
    }

    /// The grouped pair: routes grouped by binding (`group_routes`), every
    /// blob bound at its expert index, three dispatches. `mutate` edits the
    /// chunk list before upload, for the mutation cases.
    fn grouped_pair(
        &mut self,
        mutate: impl FnOnce(&mut Vec<MoeGroupChunk>),
    ) -> (Vec<u16>, Vec<u16>) {
        self.grouped_pair_with(GROUPED_PAIRS, GroupedArm::Exact, mutate)
    }

    /// [`Self::grouped_pair`] with chunks of up to `max_pairs`, through the
    /// kernels `arm` names.
    fn grouped_pair_with(
        &mut self,
        max_pairs: usize,
        arm: GroupedArm,
        mutate: impl FnOnce(&mut Vec<MoeGroupChunk>),
    ) -> (Vec<u16>, Vec<u16>) {
        let (d, f, top_k, tokens, silu) = (self.d, self.f, self.top_k, self.tokens, self.use_silu);
        let (mut chunks, pairs) = group_routes_with(&self.routes, top_k as u32, max_pairs);
        mutate(&mut chunks);

        let x_buf = self.context.new_buffer_with_data(&to_le(&self.x));
        let acts_buf = self
            .context
            .new_buffer_with_data(&vec![0u8; tokens * top_k * f * 2]);
        // NaN-filled, so a term the reduce reads but no chunk wrote shows.
        let terms_buf = self
            .context
            .new_buffer_with_data(&f32::NAN.to_le_bytes().repeat(tokens * top_k * d));
        let y_buf = self.context.new_output_buffer((tokens * d * 2) as u64);
        let routing16: Vec<f16> = self.weights.iter().map(|&w| f16::from_f32(w)).collect();
        let routing_buf = self.context.new_buffer_with_data(&to_le(&routing16));
        let residual_buf = self.context.new_buffer_with_data(&to_le(&self.residual));
        let chunks_buf = self
            .context
            .new_buffer_with_data(&MoeGroupChunk::bytes(&chunks));
        let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
        let pairs_buf = self.context.new_buffer_with_data(&pair_bytes);

        let routed = RoutedBlobsGroupedBuffer::new(&mut self.context, silu).expect("arg buffer");
        let blob_refs: Vec<(&Buffer, u64)> = self.blobs.iter().map(|b| (b, 0u64)).collect();
        routed
            .bind(&mut self.context, silu, &blob_refs)
            .expect("bind blobs");
        let groups = GroupedRoutes {
            chunks: (&chunks_buf, 0),
            pairs: (&pairs_buf, 0),
            chunk_count: chunks.len() as u32,
            bound: self.blobs.len() as u32,
            mma: arm == GroupedArm::Mma,
        };

        let pass = self.context.begin_pass();
        for blob in &self.blobs {
            pass.use_read_buffer(blob);
        }
        if arm == GroupedArm::TensorOp {
            encode_moe_prefill_grouped_tensorop_phase1_kquant(
                &mut self.context,
                &pass,
                self.gate_up,
                &routed,
                &self.offsets,
                (&x_buf, 0),
                (&acts_buf, 0),
                groups,
                d as u32,
                f as u32,
                top_k as u32,
                silu,
            )
        } else {
            encode_moe_prefill_grouped_phase1_kquant(
                &mut self.context,
                &pass,
                self.gate_up,
                &routed,
                &self.offsets,
                (&x_buf, 0),
                (&acts_buf, 0),
                groups,
                d as u32,
                f as u32,
                top_k as u32,
                silu,
            )
        }
        .expect("grouped phase1");
        if arm == GroupedArm::TensorOp {
            encode_moe_prefill_grouped_tensorop_phase2_kquant(
                &mut self.context,
                &pass,
                self.down,
                &routed,
                &self.offsets,
                (&acts_buf, 0),
                (&routing_buf, 0),
                (&terms_buf, 0),
                groups,
                d as u32,
                f as u32,
                top_k as u32,
                silu,
            )
        } else {
            encode_moe_prefill_grouped_phase2_kquant(
                &mut self.context,
                &pass,
                self.down,
                &routed,
                &self.offsets,
                (&acts_buf, 0),
                (&routing_buf, 0),
                (&terms_buf, 0),
                groups,
                d as u32,
                f as u32,
                top_k as u32,
                silu,
            )
        }
        .expect("grouped phase2");
        encode_moe_prefill_grouped_reduce(
            &mut self.context,
            &pass,
            (&terms_buf, 0),
            (&residual_buf, 0),
            (&y_buf, 0),
            d as u32,
            top_k as u32,
            tokens as u32,
            silu,
        )
        .expect("grouped reduce");
        self.last_grouped_gpu_s = pass.commit_and_wait_with_gpu_time();

        (
            read_f16_bits(&acts_buf, tokens * top_k * f),
            read_f16_bits(&y_buf, tokens * d),
        )
    }
}

fn assert_bits_equal(name: &str, got: &[u16], want: &[u16]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g, w,
            "{name}: element {i} differs (got {g:#06x} want {w:#06x})"
        );
    }
}

fn assert_bits_differ(name: &str, got: &[u16], want: &[u16]) {
    assert!(
        got.iter().zip(want.iter()).any(|(&g, &w)| g != w),
        "{name}: mutation produced IDENTICAL output; the oracle cannot see it"
    );
}

fn assert_finite_and_live(name: &str, bits: &[u16]) {
    assert!(
        bits.iter().all(|&b| f16::from_bits(b).is_finite()),
        "{name}: non-finite output; the fixture's scales are wrong, not the kernel"
    );
    assert!(
        bits.iter()
            .any(|&b| f16::from_bits(b).to_f32().abs() > 1e-3),
        "{name}: output is all near zero; the fixture cannot discriminate"
    );
}

fn check(fixture: &mut Fixture) {
    let (want_acts, want_y) = fixture.decode_pair_sequential();
    assert_finite_and_live("oracle acts", &want_acts);
    assert_finite_and_live("oracle y", &want_y);
    let (got_acts, got_y) = fixture.batched_pair(None, None);
    assert_bits_equal("acts", &got_acts, &want_acts);
    assert_bits_equal("y", &got_y, &want_y);
}

/// The real Qwen4-35B-A3B routed shape (D=2048, F=512, top-8), one fixture
/// per layer kind the install has. The long reduce at the real shape is
/// the order-sensitivity sentinel, as in the sibling files.
#[test]
fn q4_k_over_q5_k_is_bit_identical_at_the_real_shape() {
    check(&mut Fixture::new(Q4K, Q5K, 2048, 512, 8, 4, 20, true));
}

#[test]
fn q5_k_over_q6_k_is_bit_identical_at_the_real_shape() {
    check(&mut Fixture::new(Q5K, Q6K, 2048, 512, 8, 4, 20, true));
}

#[test]
fn q4_k_over_q6_k_is_bit_identical_at_the_real_shape() {
    check(&mut Fixture::new(Q4K, Q6K, 2048, 512, 8, 4, 20, true));
}

/// Q4_K down: not in the 35B install, but the runtime maps a Q4_K phase 2 to
/// this pair (qwen3moe-style Q4_K_M experts), so it is held to decode too.
#[test]
fn q4_k_over_q4_k_is_bit_identical_at_the_real_shape() {
    check(&mut Fixture::new(Q4K, Q4K, 2048, 512, 8, 4, 20, true));
}

/// The full micro-batch width over a 32-expert union, the binding ceiling.
#[test]
fn the_kquant_pair_runs_at_the_full_batch_width() {
    check(&mut Fixture::new(Q4K, Q5K, 256, 256, 8, 16, 32, true));
}

/// Top-10 on Q5_K, the one type here with a ten-slot decode kernel.
#[test]
fn q5_k_top_ten_matches_the_k10_decode_kernel() {
    check(&mut Fixture::new(Q5K, Q5K, 512, 256, 10, 5, 24, true));
}

/// The gelu specialization reaches both arms; paired with the discriminator
/// below, which shows silu and gelu are different functions on this fixture.
#[test]
fn the_gelu_specialization_is_bit_identical_too() {
    check(&mut Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, false));
}

#[test]
fn silu_and_gelu_are_different_functions_on_this_fixture() {
    let (_, silu_y) = Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, true).batched_pair(None, None);
    let (_, gelu_y) = Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, false).batched_pair(None, None);
    assert_bits_differ("activation constant", &silu_y, &gelu_y);
}

/// MUTATION 1: swapping one token's routing weights across ranks changes
/// the rank-ordered reduce, so the comparison must fail.
#[test]
fn mutating_rank_weights_breaks_kquant_parity() {
    let mut fixture = Fixture::new(Q4K, Q5K, 2048, 512, 8, 4, 20, true);
    let (.., want_y) = fixture.decode_pair_sequential();
    let mut weights = fixture.weights.clone();
    weights.swap(2 * fixture.top_k, 2 * fixture.top_k + 1);
    let (.., got_y) = fixture.batched_pair(Some(weights), None);
    assert_bits_differ("y", &got_y, &want_y);
}

/// MUTATION 2: dropping the final route leaves its acts row zero, so the
/// last token's output must differ.
#[test]
fn dropping_a_route_breaks_kquant_parity() {
    let mut fixture = Fixture::new(Q5K, Q6K, 2048, 512, 8, 4, 20, true);
    let (.., want_y) = fixture.decode_pair_sequential();
    let (.., got_y) = fixture.batched_pair(None, Some(fixture.routes.len() - 1));
    assert_bits_differ("y", &got_y, &want_y);
}

/// S3: an out-of-range binding index is masked to a zero contribution in
/// both phases, never read, and the output stays finite.
#[test]
fn an_out_of_range_slot_is_masked_not_read() {
    let mut fixture = Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, true);
    let (.., want_y) = fixture.decode_pair_sequential();
    fixture.routes[0].slot = 999;
    let (got_acts, got_y) = fixture.batched_pair(None, None);
    assert!(got_acts.iter().all(|&b| f16::from_bits(b).is_finite()));
    assert!(got_y.iter().all(|&b| f16::from_bits(b).is_finite()));
    assert_bits_differ("y", &got_y, &want_y);
}

/// A top_k with no bit-identical decode pair is refused, not run: below
/// eight the decode kernel adds padded `+0.0f` terms the wide reduce does
/// not, and top-10 has a decode kernel only for Q5_K.
#[test]
fn a_top_k_without_a_matching_decode_pair_is_refused() {
    let mut context = MetalContext::new().expect("Metal device");
    let routed = new_routed_blobs_wide_kquant(&mut context, true).expect("arg buffer");
    let scratch = context.new_output_buffer(4096);
    let offsets = MoeExpertOffsets {
        gate_w: 0,
        gate_s: 0,
        gate_b: 0,
        up_w: 0,
        up_s: 0,
        up_b: 0,
        down_w: 0,
        down_s: 0,
        down_b: 0,
    };
    for (kind, top_k) in [(Q4K, 6), (Q4K, 10), (Q6K, 10), (Q5K, 9)] {
        let pass = context.begin_pass();
        let p1 = encode_moe_prefill_phase1_kquant(
            &mut context,
            &pass,
            kind,
            &routed,
            &offsets,
            (&scratch, 0),
            (&scratch, 0),
            (&scratch, 0),
            256,
            256,
            top_k,
            1,
            true,
        );
        let p2 = encode_moe_prefill_phase2_fused_wide_kquant(
            &mut context,
            &pass,
            kind,
            &routed,
            &offsets,
            (&scratch, 0),
            (&scratch, 0),
            (&scratch, 0),
            (&scratch, 0),
            (&scratch, 0),
            256,
            256,
            top_k,
            1,
            true,
        );
        // Both refusals return before encoding, so the pass is empty.
        pass.commit_and_wait();
        assert!(p1.is_err(), "{kind:?} top-{top_k} phase 1 must be refused");
        assert!(p2.is_err(), "{kind:?} top-{top_k} phase 2 must be refused");
    }
}

// ---------------------------------------------------------------------------
// The expert-grouped pair (`moe_prefill_grouped_gguf.metal`): same oracle,
// same bar. Each expert's rows are decoded once for all of its pairs, and
// the rank-ordered reduce runs in its own dispatch over F32 terms.
// ---------------------------------------------------------------------------

fn check_grouped(fixture: &mut Fixture) {
    let (want_acts, want_y) = fixture.decode_pair_sequential();
    assert_finite_and_live("oracle acts", &want_acts);
    assert_finite_and_live("oracle y", &want_y);
    let (got_acts, got_y) = fixture.grouped_pair(|_| {});
    assert_bits_equal("grouped acts", &got_acts, &want_acts);
    assert_bits_equal("grouped y", &got_y, &want_y);
}

#[test]
fn grouped_q4_k_over_q5_k_is_bit_identical_at_the_real_shape() {
    check_grouped(&mut Fixture::new(Q4K, Q5K, 2048, 512, 8, 4, 20, true));
}

#[test]
fn grouped_q5_k_over_q6_k_is_bit_identical_at_the_real_shape() {
    check_grouped(&mut Fixture::new(Q5K, Q6K, 2048, 512, 8, 4, 20, true));
}

#[test]
fn grouped_q4_k_over_q6_k_is_bit_identical_at_the_real_shape() {
    check_grouped(&mut Fixture::new(Q4K, Q6K, 2048, 512, 8, 4, 20, true));
}

#[test]
fn grouped_q4_k_over_q4_k_is_bit_identical_at_the_real_shape() {
    check_grouped(&mut Fixture::new(Q4K, Q4K, 2048, 512, 8, 4, 20, true));
}

/// 24 tokens over 10 experts: about 19 pairs per expert, so experts split
/// across chunks and chunks carry the full eight pairs.
#[test]
fn grouped_pair_splits_crowded_experts_into_chunks_bit_identically() {
    check_grouped(&mut Fixture::crowded(Q4K, Q6K, 512, 256, 8, 24, 10));
    check_grouped(&mut Fixture::crowded(Q5K, Q5K, 512, 256, 8, 24, 10));
}

#[test]
fn grouped_q5_k_top_ten_matches_the_k10_decode_kernel() {
    check_grouped(&mut Fixture::new(Q5K, Q5K, 512, 256, 10, 5, 24, true));
}

#[test]
fn grouped_gelu_specialization_is_bit_identical_too() {
    check_grouped(&mut Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, false));
}

/// MUTATION: dropping the last chunk leaves its pairs' terms NaN, and the
/// reduce must read them, so the output must differ.
#[test]
fn grouped_dropping_a_chunk_breaks_parity() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    let (.., want_y) = fixture.decode_pair_sequential();
    let (.., got_y) = fixture.grouped_pair(|chunks| {
        chunks.pop();
    });
    assert_bits_differ("grouped y", &got_y, &want_y);
}

/// MUTATION: pointing a chunk at its neighbour expert's blob must show.
#[test]
fn grouped_wrong_binding_breaks_parity() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    let (.., want_y) = fixture.decode_pair_sequential();
    let (.., got_y) = fixture.grouped_pair(|chunks| {
        chunks[0].binding = (chunks[0].binding + 1) % 10;
    });
    assert_bits_differ("grouped y", &got_y, &want_y);
}

/// S3: a binding at or past the bound count is masked (phase 1 writes
/// nothing, phase 2 writes zero terms), never read, and the output stays
/// finite.
#[test]
fn grouped_out_of_range_binding_is_masked_not_read() {
    let mut fixture = Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, true);
    let (.., want_y) = fixture.decode_pair_sequential();
    let (got_acts, got_y) = fixture.grouped_pair(|chunks| chunks[0].binding = 999);
    assert!(got_acts.iter().all(|&b| f16::from_bits(b).is_finite()));
    assert!(got_y.iter().all(|&b| f16::from_bits(b).is_finite()));
    assert_bits_differ("grouped y", &got_y, &want_y);
}

// ---------------------------------------------------------------------------
// The matrix-unit grouped pair (`MOE_PREFILL_GROUPED_MMA`). KL-BOUNDED, so
// not the oracle's bits. The bar, after `moe_inkling2_grouped_mma.rs`:
// - accuracy against the decode oracle, within two FP16 ULPs of each row's
//   largest value;
// - chunking independence: a pair's bits do not depend on which pairs share
//   its chunk or which column of a tile it lands in (chunks of 32, 7, 1);
// - determinism.
// ---------------------------------------------------------------------------

fn f16s(bits: &[u16]) -> Vec<f64> {
    bits.iter().map(|&b| f16::from_bits(b).to_f64()).collect()
}

/// Worst |got - want| over the RMS of `want`'s row, per row of `width`.
fn worst_row_relative(got: &[u16], want: &[u16], width: usize) -> f64 {
    let (g, w) = (f16s(got), f16s(want));
    let mut worst = 0f64;
    for (gr, wr) in g.chunks(width).zip(w.chunks(width)) {
        let rms = (wr.iter().map(|v| v * v).sum::<f64>() / wr.len() as f64).sqrt();
        assert!(rms > 1e-3, "fixture row too small to prove anything: {rms}");
        for (a, b) in gr.iter().zip(wr) {
            worst = worst.max((a - b).abs() / rms);
        }
    }
    worst
}

/// Worst |got - want| over the largest |want| of its row.
fn worst_row_max_relative(got: &[u16], want: &[u16], width: usize) -> f64 {
    let (g, w) = (f16s(got), f16s(want));
    let mut worst = 0f64;
    for (gr, wr) in g.chunks(width).zip(w.chunks(width)) {
        let max = wr.iter().fold(0f64, |m, v| m.max(v.abs()));
        for (a, b) in gr.iter().zip(wr) {
            worst = worst.max((a - b).abs() / max);
        }
    }
    worst
}

fn check_grouped_mma(fixture: &mut Fixture, label: &str) {
    let (want_acts, want_y) = fixture.decode_pair_sequential();
    assert_finite_and_live("oracle y", &want_y);
    let (acts, y) = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::Mma, |_| {});
    assert_finite_and_live("mma acts", &acts);
    assert_finite_and_live("mma y", &y);
    let worst_acts = worst_row_relative(&acts, &want_acts, fixture.f);
    let worst_y = worst_row_relative(&y, &want_y, fixture.d);
    let worst_acts_max = worst_row_max_relative(&acts, &want_acts, fixture.f);
    let worst_y_max = worst_row_max_relative(&y, &want_y, fixture.d);
    eprintln!("{label}: mma vs decode pair, worst |diff| / row rms: acts {worst_acts:.2e}, y {worst_y:.2e}; / row max: acts {worst_acts_max:.2e}, y {worst_y_max:.2e}");
    // FP16 rounding of acts and y dominates either form. Measured against
    // the row's largest value: one FP16 ULP there is 2^-10 ~ 9.8e-4, and the
    // worst case measured 8.6e-4 (2026-12-06). Against the row RMS the same
    // one-ULP step reads 5e-3 on rows whose max is ~6x their RMS, so the
    // RMS figure is printed, not bounded. The bound is two ULPs.
    assert!(
        worst_acts_max < 2e-3,
        "{label}: mma acts off the decode pair: {worst_acts_max}"
    );
    assert!(
        worst_y_max < 2e-3,
        "{label}: mma y off the decode pair: {worst_y_max}"
    );

    for max_pairs in [7usize, 1] {
        let other = fixture.grouped_pair_with(max_pairs, GroupedArm::Mma, |_| {});
        assert!(
            other.0 == acts,
            "{label}: mma acts depend on chunking ({max_pairs} per chunk)"
        );
        assert!(
            other.1 == y,
            "{label}: mma y depends on chunking ({max_pairs} per chunk)"
        );
    }
    let again = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::Mma, |_| {});
    assert!(again == (acts, y), "{label}: mma pair is not deterministic");
}

#[test]
fn grouped_mma_q4_k_over_q5_k_at_the_real_shape() {
    check_grouped_mma(
        &mut Fixture::crowded(Q4K, Q5K, 2048, 512, 8, 24, 10),
        "q4k/q5k",
    );
}

#[test]
fn grouped_mma_q5_k_over_q6_k_at_the_real_shape() {
    check_grouped_mma(
        &mut Fixture::crowded(Q5K, Q6K, 2048, 512, 8, 24, 10),
        "q5k/q6k",
    );
}

#[test]
fn grouped_mma_q4_k_over_q6_k_at_the_real_shape() {
    check_grouped_mma(
        &mut Fixture::crowded(Q4K, Q6K, 2048, 512, 8, 24, 10),
        "q4k/q6k",
    );
}

/// More than 32 pairs on one expert: chunks split mid-expert.
#[test]
fn grouped_mma_splits_crowded_experts_into_chunks() {
    check_grouped_mma(
        &mut Fixture::crowded(Q5K, Q5K, 512, 256, 8, 48, 9),
        "q5k crowded",
    );
}

#[test]
fn grouped_mma_q5_k_top_ten_and_gelu() {
    check_grouped_mma(
        &mut Fixture::new(Q5K, Q5K, 512, 256, 10, 5, 24, true),
        "q5k top-10",
    );
    check_grouped_mma(
        &mut Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, false),
        "gelu",
    );
}

/// The MMA arm must not be the exact arm under another name: on this
/// fixture its bits differ somewhere (if this ever fails, the kernel
/// selection is wrong, not the math).
#[test]
fn grouped_mma_is_a_different_kernel_from_the_exact_pair() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    let exact = fixture.grouped_pair(|_| {});
    let mma = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::Mma, |_| {});
    assert_bits_differ("mma y", &mma.1, &exact.1);
}

/// An out-of-range binding writes zero terms in the MMA arm too, so the
/// output stays finite and the bad expert's bytes are never read.
#[test]
fn grouped_mma_out_of_range_binding_is_masked_not_read() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    let (_, y) = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::Mma, |chunks| {
        chunks[0].binding = 4096;
    });
    assert!(
        y.iter().all(|&b| f16::from_bits(b).is_finite()),
        "masked chunk left a non-finite output"
    );
}

// ---------------------------------------------------------------------------
// The tensor-op grouped pair (`MOE_PREFILL_GROUPED_TENSOROP`,
// docs/designs/tensor-ops.md phase 2). Metal 4 `matmul2d` with FP16
// operands: on M4 it runs as shader code, on M5-class GPUs on the matrix
// units. Same bar as the MMA pair (accuracy against the decode oracle,
// chunking independence, determinism), with its own measured accuracy bound
// because the K-quant weights are rounded to FP16. Skipped where Metal 4
// does not compile.
// ---------------------------------------------------------------------------

/// Worst |diff| / row max the tensor-op pair may show against the decode
/// oracle: two FP16 ULPs at the row max, the MMA pair's bound. Measured on
/// M4 Max (2026-12-16, matmul2d as shader code): 8.5e-4 to 9.6e-4 on most
/// cases, 1.78e-3 on the crowded Q5_K case. FP16 weight operands cost about
/// that much over the FP32 MMA pair. M5 matrix units may round differently;
/// this test is the first item of the M5 gate.
const TENSOROP_ROW_MAX_BOUND: f64 = 2e-3;

fn check_grouped_tensorop(fixture: &mut Fixture, label: &str) {
    if !grouped_tensorop_available(&mut fixture.context, fixture.use_silu) {
        eprintln!("{label}: tensor-op grouped pair skipped, Metal 4 does not compile here");
        return;
    }
    let (want_acts, want_y) = fixture.decode_pair_sequential();
    assert_finite_and_live("oracle y", &want_y);
    let (acts, y) = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::TensorOp, |_| {});
    assert_finite_and_live("tensor-op acts", &acts);
    assert_finite_and_live("tensor-op y", &y);
    let worst_acts = worst_row_max_relative(&acts, &want_acts, fixture.f);
    let worst_y = worst_row_max_relative(&y, &want_y, fixture.d);
    eprintln!(
        "{label}: tensor-op vs decode pair, worst |diff| / row max: acts {worst_acts:.2e}, y {worst_y:.2e}"
    );
    assert!(
        worst_acts < TENSOROP_ROW_MAX_BOUND,
        "{label}: tensor-op acts off the decode pair: {worst_acts}"
    );
    assert!(
        worst_y < TENSOROP_ROW_MAX_BOUND,
        "{label}: tensor-op y off the decode pair: {worst_y}"
    );
    for max_pairs in [7usize, 1] {
        let other = fixture.grouped_pair_with(max_pairs, GroupedArm::TensorOp, |_| {});
        assert!(
            other.0 == acts,
            "{label}: tensor-op acts depend on chunking ({max_pairs} per chunk)"
        );
        assert!(
            other.1 == y,
            "{label}: tensor-op y depends on chunking ({max_pairs} per chunk)"
        );
    }
    let again = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::TensorOp, |_| {});
    assert!(
        again == (acts, y),
        "{label}: tensor-op pair is not deterministic"
    );
}

#[test]
fn grouped_tensorop_q4_k_over_q5_k_at_the_real_shape() {
    check_grouped_tensorop(
        &mut Fixture::crowded(Q4K, Q5K, 2048, 512, 8, 24, 10),
        "q4k/q5k",
    );
}

#[test]
fn grouped_tensorop_q5_k_over_q6_k_at_the_real_shape() {
    check_grouped_tensorop(
        &mut Fixture::crowded(Q5K, Q6K, 2048, 512, 8, 24, 10),
        "q5k/q6k",
    );
}

#[test]
fn grouped_tensorop_q4_k_over_q6_k_at_the_real_shape() {
    check_grouped_tensorop(
        &mut Fixture::crowded(Q4K, Q6K, 2048, 512, 8, 24, 10),
        "q4k/q6k",
    );
}

/// More than 32 pairs on one expert: chunks split mid-expert.
#[test]
fn grouped_tensorop_splits_crowded_experts_into_chunks() {
    check_grouped_tensorop(
        &mut Fixture::crowded(Q5K, Q5K, 512, 256, 8, 48, 9),
        "q5k crowded",
    );
}

#[test]
fn grouped_tensorop_q5_k_top_ten_and_gelu() {
    check_grouped_tensorop(
        &mut Fixture::new(Q5K, Q5K, 512, 256, 10, 5, 24, true),
        "q5k top-10",
    );
    check_grouped_tensorop(
        &mut Fixture::new(Q4K, Q6K, 512, 256, 8, 4, 20, false),
        "gelu",
    );
}

/// The tensor-op arm is not the MMA arm under another name.
#[test]
fn grouped_tensorop_is_a_different_kernel_from_the_mma_pair() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    if !grouped_tensorop_available(&mut fixture.context, fixture.use_silu) {
        return;
    }
    let mma = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::Mma, |_| {});
    let to = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::TensorOp, |_| {});
    assert_bits_differ("tensor-op y", &to.1, &mma.1);
}

/// An out-of-range binding writes zero terms in the tensor-op arm too.
#[test]
fn grouped_tensorop_out_of_range_binding_is_masked_not_read() {
    let mut fixture = Fixture::crowded(Q4K, Q5K, 512, 256, 8, 24, 10);
    if !grouped_tensorop_available(&mut fixture.context, fixture.use_silu) {
        return;
    }
    let (_, y) = fixture.grouped_pair_with(GROUPED_MMA_PAIRS, GroupedArm::TensorOp, |chunks| {
        chunks[0].binding = 4096;
    });
    assert!(
        y.iter().all(|&b| f16::from_bits(b).is_finite()),
        "masked chunk left a non-finite output"
    );
}

// ---------------------------------------------------------------------------
// Bench: GPU time of the three grouped arms at qwen4_exp's routed shape
// (D=2048, F=512, top-8, the real-shape cases above), synthetic
// Q4_K/Q4_K/Q5_K bytes. Reports, does not
// assert. On M4 the tensor-op arm runs `matmul2d` as shader code; the number
// that decides anything is the M5 one (docs/designs/tensor-ops.md).
//
//   cargo test -p turbospark-gpu --release --test moe_prefill_batch_kquant_parity \
//     grouped_arms_gpu_time -- --ignored --nocapture
// ---------------------------------------------------------------------------

#[test]
#[ignore = "benchmark: needs a real Metal device, reports rather than asserts"]
fn grouped_arms_gpu_time() {
    const REPS: usize = 15;
    const WARMUP: usize = 3;
    // 64 experts with the crowded routing: tokens * 8 / 64 pairs each, so
    // 128 tokens put 16 pairs on every expert and 512 put 64 (two chunks).
    let experts = 64;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for tokens in [16usize, 64, 128, 512] {
        let mut fixture = Fixture::crowded(Q4K, Q5K, 2048, 512, 8, tokens, experts);
        let tensorop = grouped_tensorop_available(&mut fixture.context, fixture.use_silu);
        let arms: Vec<(&str, usize, GroupedArm)> = [
            ("exact", GROUPED_PAIRS, GroupedArm::Exact),
            ("mma", GROUPED_MMA_PAIRS, GroupedArm::Mma),
            ("tensorop", GROUPED_MMA_PAIRS, GroupedArm::TensorOp),
        ]
        .into_iter()
        .filter(|a| tensorop || a.2 != GroupedArm::TensorOp)
        .collect();
        let mut times = vec![Vec::new(); arms.len()];
        // Interleaved, so drift lands on every arm; the first WARMUP rounds
        // prime a cold device and are dropped.
        for rep in 0..WARMUP + REPS {
            for (i, &(_, max_pairs, arm)) in arms.iter().enumerate() {
                fixture.grouped_pair_with(max_pairs, arm, |_| {});
                if rep >= WARMUP {
                    times[i].push(fixture.last_grouped_gpu_s * 1e3);
                }
            }
        }
        let report: Vec<String> = arms
            .iter()
            .zip(times)
            .map(|(a, t)| format!("{} {:.3} ms", a.0, median(t)))
            .collect();
        eprintln!(
            "grouped pair, {tokens} tokens x top-8 over {experts} experts: {}{}",
            report.join(", "),
            if tensorop {
                ""
            } else {
                " (tensor-op unavailable)"
            }
        );
    }
}
