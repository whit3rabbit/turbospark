//! Vision subsystem public methods and controls for `RealForwardRunner`.

use std::path::Path;

use crate::real_forward::RealForwardRunner;
use crate::real_forward_types::RealForwardError;

/// The FP16 residual-stream rows of one LFM3-VL tower run, as raw bits:
/// `[patches, hidden]` after the patch embedding and after each block.
#[derive(Debug, Default)]
pub struct Lfm3VlStageRows {
    pub patch_embed: Vec<u16>,
    pub blocks: Vec<Vec<u16>>,
}

impl RealForwardRunner {
    /// Whether this install declares a vision tower.
    ///
    /// Asks the ARCH rather than whether one has been opened: the tower is
    /// built lazily, so `self.vision.is_none()` means "no image yet" on an
    /// install that has one. Which tower it is, and so which encode path a
    /// front end takes, is `vision_config().tower`: the qwen tower through
    /// [`Self::encode_image`], the Gemma 4 one through
    /// [`Self::encode_image_gemma4`].
    pub fn has_vision_tower(&self) -> bool {
        // Unlimited-OCR-2's tower has its own file and geometry, so it declares
        // no `VisionConfig`, and its front ends take the family's own path.
        self.arch.vision.is_active() || self.real_unlimited_ocr2.is_some()
    }

    /// This install's vision configuration, as the manifest declares it.
    ///
    /// The special token ids and the patch geometry a front end needs to
    /// build a prompt, read off the INSTALL rather than recalled: they are
    /// per-checkpoint and a constant here would be AGENTS.md Gotcha 38's
    /// shape. Returns `VisionConfig::NONE` on an install with no tower, whose
    /// `is_active()` is false.
    pub fn vision_config(&self) -> &model_io::VisionConfig {
        &self.arch.vision
    }

    /// Bytes the vision tower's slot cache pins, `VISION_SLOTS x
    /// block_stride`. `None` until the tower has been opened.
    ///
    /// This plus [`Self::vision_last_scratch_bytes`] is the whole of the
    /// tower's residency: the blocks stream, so nothing else about the tower
    /// is held between images.
    pub fn vision_slot_bytes(&self) -> Option<u64> {
        self.vision
            .as_ref()
            .map(|v| v.slot_bytes)
            .or_else(|| self.lfm3_vision.as_ref().map(|v| v.slot_bytes))
    }

    /// What the last page's scratch actually allocated.
    pub fn vision_last_scratch_bytes(&self) -> Option<u64> {
        self.vision
            .as_ref()
            .map(|v| v.last_scratch_bytes)
            .or_else(|| self.qwen25_vision.as_ref().map(|v| v.last_scratch_bytes))
            .or_else(|| self.qwen2_vision.as_ref().map(|v| v.last_scratch_bytes))
            .or_else(|| self.muse_vision.as_ref().map(|v| v.last_scratch_bytes))
            .or_else(|| self.inkling2_vision.as_ref().map(|v| v.last_scratch_bytes))
    }

    /// What a page of `seq` patches WOULD cost in scratch, predicted rather
    /// than measured.
    ///
    /// The sizing a caller budgeting a page would use, and the thing
    /// [`Self::vision_last_scratch_bytes`] is worth checking against -- a
    /// formula compared only against itself asserts nothing.
    pub fn vision_scratch_bytes_for(&self, seq: usize) -> Option<u64> {
        self.vision.as_ref().map(|v| v.scratch_bytes(seq))
    }

    /// Whether the vision tower opened under `TURBOSPARK_VISION_RESIDENCY=
    /// mapped`. `None` until the tower has been opened (lazy, on the first
    /// image); `Some(false)` is the ordinary pread streamer.
    ///
    /// Test-only engagement proof: a byte-identity check between the two
    /// residency arms cannot on its own distinguish "the mapped arm ran and
    /// produced the same output" from "the mapped arm silently fell through
    /// to pread", since both would pass parity trivially in the second case.
    pub fn vision_residency_is_mapped(&self) -> Option<bool> {
        self.vision.as_ref().map(|v| v.is_mapped_residency())
    }

    /// Overrides the vision tower's MLP row tile (Part B1,
    /// `crate::vision::scratch::VISION_MLP_TILE_ROWS` by default) after it
    /// has opened, so a test can force several loop iterations on a page far
    /// smaller than any real one would need tiling for -- e.g. a 16-patch
    /// synthetic fixture at a tile of 4, which is otherwise always a single
    /// iteration under the shipped default.
    ///
    /// No-op if no image has been encoded yet: the tower opens lazily on the
    /// first [`Self::encode_image`] call, so there is nothing here to
    /// override before that. Call `encode_image` once first to open it, then
    /// this, then `encode_image` again to see the tiled arm.
    /// A zero override is normalized to one row so scratch allocation and
    /// block dispatch continue to use the same nonempty tile.
    #[doc(hidden)]
    pub fn set_vision_mlp_tile_rows(&mut self, tile_rows: usize) {
        if let Some(vision) = self.vision.as_mut() {
            vision.mlp_tile_rows = tile_rows.max(1);
        }
    }

    /// Run one preprocessed image through the vision tower (ROADMAP M-V4).
    ///
    /// Returns the `[merged_tokens, out_hidden_size]` FP16 rows the trunk's
    /// residual stream wants; M-V5 is what injects them at the image-pad
    /// positions. Nothing in the decode path reads them yet, so calling this
    /// changes no generated token.
    ///
    /// Opens the tower on first use and keeps it for the runner's life --
    /// `VISION_SLOTS x block_stride` of pinned host memory, ~58 MiB on the
    /// real 27B, which a text-only session on the same install never pays.
    /// The per-page scratch is allocated and dropped inside this call.
    ///
    /// An install with no tower is refused BY NAME rather than answering an
    /// empty embedding: a caller that passed an image and silently got no
    /// rows would build a prompt whose image spans are filled with the
    /// placeholder token's own embedding, which reads as a model ignoring the
    /// picture rather than as an install that cannot see one.
    pub fn encode_image(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
    ) -> Result<crate::vision::VisionEmbedding, RealForwardError> {
        if self.arch.vision.tower == model_io::VisionTowerKind::Qwen25Vl {
            return self
                .encode_image_qwen25(image, params, None)
                .map(|(e, _)| e);
        }
        if matches!(
            self.arch.vision.tower,
            model_io::VisionTowerKind::Qwen2Vl | model_io::VisionTowerKind::MageVit
        ) {
            return self.encode_image_qwen2(image, params, None).map(|(e, _)| e);
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::Lfm3Vl {
            return self.encode_image_lfm3(image, params, None);
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::MuseGlimmer {
            return self.encode_image_muse(image, params, None).map(|(e, _)| e);
        }
        if self.arch.vision.tower.is_minicpm_v() {
            return self.encode_image_minicpm(image, params, None);
        }
        self.open_vision_tower()?;
        // Two disjoint fields of `self`, which is what lets the tower take
        // the context mutably while it is itself borrowed mutably.
        let tower = self.vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params);
        self.image_unless_gpu_fault(result)
    }

    /// [`Self::encode_image`] plus the residual stream at three intermediate
    /// points, for the cross-engine parity gate.
    ///
    /// Diagnostic, and reached from nothing else. It costs three readbacks of
    /// `[patches, hidden]` and the ordinary entry point pays none of them --
    /// there is no flag that could be left on.
    pub fn encode_image_with_stages(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
    ) -> Result<(crate::vision::VisionEmbedding, crate::vision::VisionStages), RealForwardError>
    {
        if self.arch.vision.tower == model_io::VisionTowerKind::Qwen25Vl {
            let (embedding, stages) = self.encode_image_qwen25(
                image,
                params,
                Some(crate::vision::VisionStages::default()),
            )?;
            return Ok((embedding, stages.expect("requested just above")));
        }
        if matches!(
            self.arch.vision.tower,
            model_io::VisionTowerKind::Qwen2Vl | model_io::VisionTowerKind::MageVit
        ) {
            let (embedding, stages) = self.encode_image_qwen2(
                image,
                params,
                Some(crate::vision::VisionStages::default()),
            )?;
            return Ok((embedding, stages.expect("requested just above")));
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::Lfm3Vl {
            // The LFM3-VL tower reports the patch embedding and every block's
            // output; the shared `VisionStages` carries the first and last.
            let mut stages = crate::vision::lfm3_vl::Lfm3VlStages::default();
            let embedding = self.encode_image_lfm3(image, params, Some(&mut stages))?;
            return Ok((
                embedding,
                crate::vision::lfm3_vl::into_vision_stages(stages),
            ));
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::MuseGlimmer {
            let (embedding, stages) = self.encode_image_muse(
                image,
                params,
                Some(crate::vision::VisionStages::default()),
            )?;
            return Ok((embedding, stages.expect("requested just above")));
        }
        if self.arch.vision.tower.is_minicpm_v() {
            let mut stages = crate::vision::minicpm::MiniCpmStages::default();
            let embedding = self.encode_image_minicpm(image, params, Some(&mut stages))?;
            return Ok((
                embedding,
                crate::vision::minicpm::into_vision_stages(stages),
            ));
        }
        self.open_vision_tower()?;
        let tower = self.vision.as_mut().expect("opened just above");
        let result = tower.run_with_stages(&mut self.context, &self.weights, image, params);
        self.image_unless_gpu_fault(result)
    }

    /// Whether this install's tower is the MiniCPM-V one, which has its own
    /// preprocessing and prompt layout and so its own front-end entry,
    /// [`Self::attach_minicpm_images`].
    pub fn is_minicpm_vision(&self) -> bool {
        self.arch.vision.is_active() && self.arch.vision.tower.is_minicpm_v()
    }

    /// The prompt-layout ids and position rule of this install's MiniCPM-V
    /// tower. Every front end takes them from here, so the 4.6 and 4.7 rules
    /// cannot be mixed up per call site. Meaningful only when
    /// [`Self::is_minicpm_vision`] holds.
    pub fn minicpm_ids(&self) -> turbospark_vision_io::MiniCpmIds {
        crate::vision::minicpm::ids_for(&self.arch.vision)
    }

    /// The whole MiniCPM-V image path for one turn: preprocess every image,
    /// expand each rendered `<|image_pad|>` into its `<image_id>`/`<image>`/
    /// fill/`</image>` run with the wrapper's positions, run the tower, and hand
    /// this runner the injection map. Returns the expanded ids to prefill.
    ///
    /// `index_ids(k)` is the image ordinal as text tokens and `token_text(id)`
    /// resolves an id against the TOKENIZER, so a vocabulary that disagrees
    /// with the kind's constant marker ids is refused here instead of
    /// splicing ids that name other tokens.
    ///
    /// Only the thumbnail is built (no slicing). Combined installs only.
    pub fn attach_minicpm_images(
        &mut self,
        rendered: &[i32],
        images: &[turbospark_vision_io::Rgb8Image],
        index_ids: &dyn Fn(usize) -> Vec<i32>,
        token_text: &dyn Fn(i32) -> Option<String>,
    ) -> Result<Vec<i32>, RealForwardError> {
        let bad = |m: String| RealForwardError::Unsupported(m);
        if !self.is_minicpm_vision() {
            return Err(bad(
                "this install's vision tower is not a MiniCPM-V one".to_string()
            ));
        }
        for (id, want) in turbospark_vision_io::MINICPM_MARKER_TOKENS {
            if token_text(id).as_deref() != Some(want) {
                return Err(bad(format!(
                    "token id {id} is {:?} in this tokenizer but the MiniCPM-V prompt layout \
                     needs {want:?}",
                    token_text(id)
                )));
            }
        }
        let path = self.vision_dir().join("preprocessor_config.json");
        let json =
            crate::model_dir_read::read_bounded_string(&path, crate::model_dir_read::CONFIG_LIMIT)
                .map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let params = turbospark_vision_io::MiniCpmParams::from_preprocessor_config_json(&json)
            .map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let prepared = images
            .iter()
            .enumerate()
            .map(|(k, image)| {
                turbospark_vision_io::minicpm_preprocess(image, &params)
                    .map_err(|e| bad(format!("image {k}: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ids = self.minicpm_ids();
        let grids: Vec<_> = prepared.iter().map(|p| p.grid).collect();
        let spliced =
            turbospark_vision_io::minicpm_splice_and_positions(rendered, &grids, &ids, index_ids)
                .map_err(|e| {
                bad(format!(
                    "cannot place {} image(s) in this prompt: {e}; the template renders one \
                         <|image_pad|> per image, so check the messages carry image parts",
                    images.len()
                ))
            })?;
        let tower_params = params.as_preprocess_params();
        let mut embeddings = Vec::with_capacity(prepared.len());
        for (k, p) in prepared.iter().enumerate() {
            embeddings.push(
                self.encode_image(p, &tower_params)
                    .map_err(|e| bad(format!("image {k}: {e}")))?,
            );
        }
        self.set_prompt_vision(&embeddings, &spliced.positions, spliced.ids.len())?;
        Ok(spliced.ids)
    }

    /// A `minicpm_v` tower's embedding, with the stages the parity test reads
    /// when `stages` is `Some`. Combined installs only: a sidecar cannot pair
    /// this tower safely, so an attached one is refused by name.
    pub(crate) fn encode_image_minicpm(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
        stages: Option<&mut crate::vision::minicpm::MiniCpmStages>,
    ) -> Result<crate::vision::VisionEmbedding, RealForwardError> {
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision_tower.* tensors to get one"
                    .to_string(),
            ));
        }
        if self.vision_sidecar_dir.is_some() {
            return Err(RealForwardError::Unsupported(
                "a minicpm_v vision tower cannot run from a sidecar".to_string(),
            ));
        }
        if self.minicpm_vision.is_none() {
            self.minicpm_vision = Some(crate::vision::minicpm::MiniCpmVisionTower::open(
                &self.install_dir,
                &self.context,
                &self.weights,
                &self.index,
                &self.arch,
            )?);
        }
        let tower = self.minicpm_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params, stages);
        self.image_unless_gpu_fault(result)
    }

    /// An `lfm3_vl` tower's embedding plus the FP16 residual stream after the
    /// patch embedding and after EVERY block, for the cross-engine probe
    /// (`scripts/lfm3_vl_tower_probe.py`). Diagnostic: the ordinary entry
    /// point pays none of the readbacks.
    ///
    /// Combined installs only: the sidecar format has no LFM3-VL pairing yet,
    /// so a sidecar-attached trunk is refused by name rather than opened
    /// against the wrong weights.
    #[doc(hidden)]
    pub fn encode_image_lfm3_stages(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
    ) -> Result<(crate::vision::VisionEmbedding, Lfm3VlStageRows), RealForwardError> {
        let mut stages = crate::vision::lfm3_vl::Lfm3VlStages::default();
        let embedding = self.encode_image_lfm3(image, params, Some(&mut stages))?;
        Ok((
            embedding,
            Lfm3VlStageRows {
                patch_embed: stages.patch_embed,
                blocks: stages.blocks,
            },
        ))
    }

    fn encode_image_lfm3(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
        stages: Option<&mut crate::vision::lfm3_vl::Lfm3VlStages>,
    ) -> Result<crate::vision::VisionEmbedding, RealForwardError> {
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision_tower.* tensors to get one"
                    .to_string(),
            ));
        }
        if self.vision_sidecar_dir.is_some() {
            return Err(RealForwardError::Unsupported(
                "an lfm3_vl vision tower cannot run from a sidecar yet".to_string(),
            ));
        }
        if self.lfm3_vision.is_none() {
            self.lfm3_vision = Some(crate::vision::lfm3_vl::Lfm3VlVisionTower::open(
                &self.install_dir,
                &self.context,
                &self.index,
                &self.arch,
            )?);
        }
        let tower = self.lfm3_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params, stages);
        self.image_unless_gpu_fault(result)
    }

    /// The Muse-Glimmer arm of [`Self::encode_image`]: the same
    /// [`crate::vision::VisionEmbedding`] as the other towers, so the prompt
    /// builders and [`Self::set_prompt_vision`] are shared.
    fn encode_image_muse(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
        capture: Option<crate::vision::VisionStages>,
    ) -> Result<
        (
            crate::vision::VisionEmbedding,
            Option<crate::vision::VisionStages>,
        ),
        RealForwardError,
    > {
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision tensors to get one"
                    .to_string(),
            ));
        }
        if self.muse_vision.is_none() {
            self.muse_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::muse::MuseVisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::muse::MuseVisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        let tower = self.muse_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params, capture);
        self.image_unless_gpu_fault(result)
    }

    /// The Qwen2.5-VL arm of [`Self::encode_image`]: the same
    /// [`crate::vision::VisionEmbedding`], so the prompt builders and
    /// [`Self::set_prompt_vision`] are shared with the qwen3 tower.
    fn encode_image_qwen25(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
        capture: Option<crate::vision::VisionStages>,
    ) -> Result<
        (
            crate::vision::VisionEmbedding,
            Option<crate::vision::VisionStages>,
        ),
        RealForwardError,
    > {
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision_tower.* tensors to get one"
                    .to_string(),
            ));
        }
        if self.qwen25_vision.is_none() {
            self.qwen25_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::qwen25::Qwen25VisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::qwen25::Qwen25VisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        let tower = self.qwen25_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params, capture);
        self.image_unless_gpu_fault(result)
    }

    /// The Qwen2-VL (and Mage-ViT) arm of [`Self::encode_image`]: the same
    /// [`crate::vision::VisionEmbedding`], so the prompt builders and
    /// [`Self::set_prompt_vision`] are shared with the qwen3 and 2.5 towers.
    fn encode_image_qwen2(
        &mut self,
        image: &turbospark_vision_io::PreprocessedImage,
        params: &turbospark_vision_io::PreprocessParams,
        capture: Option<crate::vision::VisionStages>,
    ) -> Result<
        (
            crate::vision::VisionEmbedding,
            Option<crate::vision::VisionStages>,
        ),
        RealForwardError,
    > {
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision_tower.* tensors to get one"
                    .to_string(),
            ));
        }
        if self.qwen2_vision.is_none() {
            self.qwen2_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::qwen2::Qwen2VisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::qwen2::Qwen2VisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        let tower = self.qwen2_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, image, params, capture);
        self.image_unless_gpu_fault(result)
    }

    /// Hand this runner one prompt's image rows and mRoPE position table, so
    /// the next prefill injects them (ROADMAP M-V5).
    ///
    /// Call it AFTER [`Self::encode_image`] for every image in the prompt and
    /// BEFORE producing the prompt's first token. It is inherent rather than a
    /// trait method on purpose: `LogitProducer` is implemented by a scripted
    /// mock with no notion of an image, and widening it would put a vision
    /// concept in every producer to serve one family.
    ///
    /// Two things about the lifetime. It survives a [`Self::rollback`],
    /// because a speculative rewind stays inside the prompt the map describes.
    /// It does NOT survive `reset()`, which is what makes a bulk-OCR loop safe
    /// -- page N+1's prefill cannot inherit page N's spans.
    pub fn set_prompt_vision(
        &mut self,
        embeddings: &[crate::vision::VisionEmbedding],
        positions: &turbospark_vision_io::MropePositions,
        prompt_len: usize,
    ) -> Result<(), RealForwardError> {
        // `mage_vl`'s trunk is plain qwen3 with 1-D positions. The walk that
        // built `positions` is right about the spans and wrong about the
        // positions for it, so only the spans are used. Front ends share one
        // path with the mRoPE towers because of this arm.
        if self.arch.vision.tower == model_io::VisionTowerKind::MageVit {
            let rows: Vec<Vec<u16>> = embeddings.iter().map(|e| e.rows.clone()).collect();
            return self.set_prompt_vision_flat(&rows, &positions.spans, prompt_len);
        }
        // Validated against the TRUNK's width rather than the tower's declared
        // `out_hidden_size`, because the row is about to be written into
        // `scratch.x`. A checkpoint whose two disagree is the case worth
        // catching, and reading the config for both sides would not catch it.
        let hidden = self.arch.hidden_size as usize;
        // The tower's row sets must match what this arch DECLARES: a tower
        // with deepstack returning none (or the reverse) would make the
        // trunk's per-layer adds silently skip or run short -- competent
        // output from a trunk that never saw the deep features. The count is
        // the config's, so the two sides can only disagree on an install or
        // a tower that is wrong in a way worth naming.
        let declared = self.arch.vision.deepstack_visual_indexes.len();
        let produced = embeddings.first().map(|e| e.deepstack.len()).unwrap_or(0);
        if produced != declared {
            return Err(RealForwardError::Unsupported(format!(
                "the tower produced {} deepstack row set(s) against the {} this install's \
                 config declares",
                produced, declared
            )));
        }
        let mut prompt_vision =
            crate::vision::PromptVision::new(embeddings, positions, prompt_len, hidden)?;
        // The deepstack rows' GPU twins, uploaded once per prompt rather
        // than re-written per micro-batch. A no-op for a tower without
        // deepstack.
        prompt_vision.attach_deepstack_buffers(&mut self.context)?;
        self.prompt_vision = Some(prompt_vision);
        // Refused here as well as at every Qwen4Exp pass, so the caller hears
        // it before prefill rather than at the first token. The map is dropped
        // so a refused prompt leaves no injection behind.
        if let Err(e) = self.refuse_qwen4_vision_past_qsa_budget() {
            self.prompt_vision = None;
            return Err(e);
        }
        // A placeholder span carries the same token ids whatever picture
        // filled it, so a state that consumed one is not described by its
        // ids and must never be reused (`crate::kv_prefix`'s TAINT). Without
        // this, turn two of a two-image chat answers from turn one's pixels
        // -- Gotcha 29's failure mode reached through a different door. On the
        // next record rather than now: the live state is still the previous
        // conversation, which `reset` parks intact.
        self.kv_prefix.taint_on_record();
        Ok(())
    }

    /// Hand this runner one prompt's Gemma 4 image rows: one
    /// `[span.len, text_hidden]` FP16 row set per placeholder span, in
    /// prompt order, from [`Self::encode_image_gemma4`]. The next
    /// `prefill_chunk` writes them in place of the placeholders' embeddings
    /// and runs each span with Gemma 4's bidirectional sliding mask.
    ///
    /// Positions are the plain token index (Gemma 4 has no mRoPE). The same
    /// lifetime and prefix-taint rules as [`Self::set_prompt_vision`]. Every
    /// refusal a span would hit at prefill time is checked here too, so a
    /// caller learns before encoding the prompt.
    pub fn set_prompt_vision_gemma4(
        &mut self,
        images: &[Vec<u16>],
        spans: &[turbospark_vision_io::ImageSpan],
        prompt_len: usize,
    ) -> Result<(), RealForwardError> {
        if !self.arch.vision.tower.is_gemma4_trunk()
            || self.arch.family != model_io::ModelFamily::Gemma4
            || self.real.is_none()
        {
            return Err(RealForwardError::Unsupported(
                "set_prompt_vision_gemma4 needs a Gemma 4 trunk with a Gemma 4 vision tower"
                    .to_string(),
            ));
        }
        if let Some(longest) = spans.iter().map(|s| s.len).max() {
            if let Some(reason) = self.gemma4_span_refusal(longest) {
                return Err(RealForwardError::Unsupported(reason));
            }
        }
        let hidden = self.arch.hidden_size as usize;
        self.prompt_vision = Some(crate::vision::PromptVision::flat(
            images, spans, prompt_len, hidden,
        )?);
        self.kv_prefix.taint_on_record();
        Ok(())
    }

    /// [`Self::set_prompt_vision_gemma4`] without the tower-kind check, for
    /// trunk tests on a synthetic Gemma 4 install that has no tower to encode
    /// with. The placeholder id is the arch's `image_token_id` (0 on an
    /// install that declares no tower). Every span refusal still applies.
    #[doc(hidden)]
    pub fn set_prompt_vision_gemma4_rows_for_tests(
        &mut self,
        images: &[Vec<u16>],
        spans: &[turbospark_vision_io::ImageSpan],
        prompt_len: usize,
    ) -> Result<(), RealForwardError> {
        if self.arch.family != model_io::ModelFamily::Gemma4 || self.real.is_none() {
            return Err(RealForwardError::Unsupported(
                "set_prompt_vision_gemma4_rows_for_tests needs a Gemma 4 trunk".to_string(),
            ));
        }
        if let Some(longest) = spans.iter().map(|s| s.len).max() {
            if let Some(reason) = self.gemma4_span_refusal(longest) {
                return Err(RealForwardError::Unsupported(reason));
            }
        }
        let hidden = self.arch.hidden_size as usize;
        self.prompt_vision = Some(crate::vision::PromptVision::flat(
            images, spans, prompt_len, hidden,
        )?);
        self.kv_prefix.taint_on_record();
        Ok(())
    }

    /// Drop the injection map without resetting the KV cache.
    ///
    /// `reset()` already does this and is what an ordinary generation loop
    /// calls. This is for a caller that wants to continue the SAME context
    /// with the images behind it -- past the last span every position is text
    /// anyway, so the only thing still being read is `rope_position`, and
    /// dropping the map would silently move it back to the raw token index.
    /// Reach for it only when that is what you mean.
    pub fn clear_prompt_vision(&mut self) {
        self.prompt_vision = None;
        self.kv_prefix.cancel_taint_on_record();
        self.clear_unlimited_ocr2_prompt();
    }

    /// The injection map currently set, if any.
    pub fn prompt_vision(&self) -> Option<&crate::vision::PromptVision> {
        self.prompt_vision.as_ref()
    }

    fn open_vision_tower(&mut self) -> Result<(), RealForwardError> {
        qwen_tower_only(&self.arch.vision)?;
        if !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no vision tower; repack the checkpoint with its \
                 vision_tower.* tensors to get one"
                    .to_string(),
            ));
        }
        if self.vision.is_none() {
            self.vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => {
                    crate::vision::VisionTower::open_with_sidecar(dir, &self.context, &self.arch)?
                }
                None => crate::vision::VisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        Ok(())
    }

    /// Attach a standalone vision sidecar directory (vision memory sidecar,
    /// Part A2) to an already-open, text-only trunk, so the NEXT image
    /// processed on this session opens its tower from `dir` instead of
    /// refusing for lack of one.
    ///
    /// Call this once, before the first image -- there is no supported way
    /// to detach or replace a sidecar once attached, matching the tower's
    /// own "opens once, lazily" contract. Does NOT open the tower itself:
    /// that still happens lazily on the first [`Self::encode_image`] call,
    /// for the same reason a combined install's tower does (a text-only
    /// session on a sidecar-attached trunk still pays nothing for it until
    /// an image actually arrives).
    ///
    /// Four refusals, checked in this order:
    /// - a sidecar is already attached to this session (double-attach, or
    ///   attach after the tower has already opened from an earlier attach --
    ///   both leave [`Self::vision_dir`]'s backing field `Some`, which is
    ///   what this checks);
    /// - the trunk's OWN install already declares a vision tower (attaching
    ///   a second one would mean two towers for one session);
    /// - `dir` does not validate as a sidecar (`model_io::load_vision_sidecar`
    ///   surfaces the reason: missing record, unknown family, a manifest
    ///   that fails structural validation, or a record/manifest hidden-size
    ///   disagreement internal to the sidecar itself);
    /// - the sidecar's declared pairing (`family`, `hidden_size`) does not
    ///   match this trunk's.
    ///
    /// On success, `self.arch.vision` becomes the sidecar's `VisionConfig`,
    /// so [`Self::has_vision_tower`] and [`Self::vision_config`] read exactly
    /// as they would for a combined install from this point on.
    pub fn attach_vision_sidecar(&mut self, dir: &Path) -> Result<(), RealForwardError> {
        if let Some(existing) = &self.vision_sidecar_dir {
            return Err(RealForwardError::Unsupported(format!(
                "a vision sidecar is already attached at {} for this session; attach happens \
                 once, before the first image is encoded",
                existing.display()
            )));
        }
        if self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(format!(
                "this session's own trunk install ({}) already declares a vision tower; \
                 attaching a sidecar at {} would be a second tower for one session, which is \
                 not supported",
                self.install_dir.display(),
                dir.display()
            )));
        }
        let (record, vision) =
            model_io::load_vision_sidecar(dir).map_err(RealForwardError::Model)?;
        let trunk_family = self.arch.family.as_str();
        if record.pairs_with.family != trunk_family {
            return Err(RealForwardError::Unsupported(format!(
                "vision sidecar at {} pairs with family {:?}, but this session's trunk is {:?}",
                dir.display(),
                record.pairs_with.family,
                trunk_family
            )));
        }
        if record.pairs_with.hidden_size != self.arch.hidden_size {
            return Err(RealForwardError::Unsupported(format!(
                "vision sidecar at {} pairs with hidden_size {}, but this session's trunk is {}",
                dir.display(),
                record.pairs_with.hidden_size,
                self.arch.hidden_size
            )));
        }
        self.vision_sidecar_dir = Some(dir.to_path_buf());
        self.arch.vision = vision;
        Ok(())
    }

    /// The directory a first image would open its tower from: the attached
    /// sidecar's directory, or this session's own install directory when
    /// none is attached (a combined install, or a text-only trunk that will
    /// refuse the image outright).
    ///
    /// The ONE place a later caller (CLI/FFI/server) should read to find
    /// `preprocessor_config.json`, so it never has to ask separately whether
    /// a sidecar is attached.
    pub fn vision_dir(&self) -> &Path {
        self.vision_sidecar_dir
            .as_deref()
            .unwrap_or(&self.install_dir)
    }

    /// Whether the tower currently open (if any) is sidecar-backed.
    ///
    /// `None` before any image is processed / no tower open, matching
    /// [`Self::vision_residency_is_mapped`]'s own precedent: a byte-identity
    /// check between a sidecar-backed run and a combined-install run cannot
    /// on its own tell "the sidecar path ran and produced this" apart from
    /// "the sidecar path silently fell through to the trunk's own tower".
    pub fn vision_is_sidecar(&self) -> Option<bool> {
        self.vision
            .as_ref()
            .map(|v| v.is_sidecar())
            .or_else(|| self.qwen25_vision.as_ref().map(|v| v.is_sidecar()))
            .or_else(|| self.qwen2_vision.as_ref().map(|v| v.is_sidecar()))
            .or_else(|| self.muse_vision.as_ref().map(|v| v.is_sidecar()))
            .or_else(|| self.inkling2_vision.as_ref().map(|v| v.is_sidecar()))
    }

    /// Free the vision tower's open resources, without forgetting a sidecar
    /// attachment (vision memory sidecar, Part C).
    ///
    /// Once opened -- lazily, on the first image a session ever processes --
    /// a tower stays open and pinned for the runner's whole life:
    /// [`crate::vision::VISION_SLOTS`] streamer slots (or the mapped-residency
    /// arm's whole-tower mapping), a 10.6 MB host `pos_table`, and, for a
    /// sidecar, a second `ResidentGpuWeights`/mmap pair of its own. A session
    /// that will never see another image -- a GUI where the user attached one
    /// file and moved on, a server whose next hundred requests are all text --
    /// has had no way to give any of that back. This is that way.
    ///
    /// Sets `Self::vision` to `None`, which frees everything the tower owns
    /// through ordinary `Drop`: the slot buffers (or the mapped buffer and its
    /// mapping), the position table, and the sidecar's own weights and mmap
    /// when one is attached. Nothing else moves. [`Self::has_vision_tower`]
    /// still reads `arch.vision.is_active()`, which this does not touch, so
    /// the install's declared capability survives release exactly as it
    /// survives never having been opened. [`Self::vision_dir`]'s backing
    /// `vision_sidecar_dir` is untouched too -- releasing forgets the OPEN
    /// RESOURCES, never the ATTACHMENT -- so the next [`Self::encode_image`]
    /// reopens the tower exactly as the first one did, from the attached
    /// sidecar if there is one or from this install if not
    /// (`open_vision_tower` reads only `vision_sidecar_dir` and `arch.vision`,
    /// neither of which this method reaches).
    pub fn release_vision_tower(&mut self) {
        self.vision = None;
        self.gemma4_vision = None;
        self.gemma4_unified_vision = None;
        self.qwen25_vision = None;
        self.qwen2_vision = None;
        self.lfm3_vision = None;
        self.clip_vision = None;
        self.muse_vision = None;
        self.inkling2_vision = None;
        self.minicpm_vision = None;
        self.pixtral_vision = None;
        self.siglip_vision = None;
        self.deepseek_ocr_vision = None;
        self.onevision_vision = None;
        self.internvl_vision = None;
        self.idefics3_vision = None;
    }

    /// `(marker, fill)` for a LLaVA prompt, read off the install, or `None`
    /// when this install's tower is not a CLIP one.
    ///
    /// `marker` is the id the template's bare `<image>` tokenizes to (LLaVA
    /// has no start or end token around an image). `fill` is what the
    /// expanded run carries: the marker itself when the trunk's table has a
    /// row for it, else id 0. The GGUF trunks carry 32,000 rows against the
    /// marker's 32,000, and the trunk range-checks every id before the blit
    /// that replaces its lookup (`docs/LLAVA_VISION_PHASE0.md`).
    pub fn clip_image_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        if !(v.is_active()
            && matches!(
                v.tower,
                model_io::VisionTowerKind::Clip
                    | model_io::VisionTowerKind::ClipNext
                    | model_io::VisionTowerKind::Pixtral
                    | model_io::VisionTowerKind::SigLipOv
            ))
        {
            return None;
        }
        let marker = v.image_token_id as i32;
        let fill = if i64::from(marker) < self.arch.vocab_size {
            marker
        } else {
            0
        };
        Some((marker, fill))
    }

    /// Whether the tower is LLaVA 1.6's, whose checkpoint templates need
    /// plain-string turns handed over as text parts
    /// (`MfTokenizer::set_string_content_as_parts`). Read it after a sidecar
    /// is attached.
    pub fn is_llava_next_vision(&self) -> bool {
        let v = &self.arch.vision;
        v.is_active() && v.tower == model_io::VisionTowerKind::ClipNext
    }

    /// `([IMG_BREAK], [IMG_END])` for a Pixtral prompt, read off the install
    /// (the manifest records them in the tower's start and end id fields), or
    /// `None` when this install's tower is not a Pixtral one. Their presence
    /// is what makes a flat-injection prompt use Pixtral's row layout.
    pub fn pixtral_break_end_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower == model_io::VisionTowerKind::Pixtral)
            .then_some((v.vision_start_token_id as i32, v.vision_end_token_id as i32))
    }

    /// Encode one image through this install's CLIP or Pixtral tower:
    /// `[patches, text_hidden]` FP16 bits, row-major over the image's grid.
    ///
    /// The tower opens lazily on the first image, from the attached sidecar
    /// when there is one and from the install otherwise. Inject the rows with
    /// [`Self::set_prompt_vision_flat`].
    pub fn encode_image_clip(
        &mut self,
        patches: &turbospark_vision_io::ClipPatches,
    ) -> Result<Vec<u16>, RealForwardError> {
        self.open_clip_tower()?;
        if self.arch.vision.tower == model_io::VisionTowerKind::SigLipOv {
            let tower = self.onevision_vision.as_mut().expect("opened just above");
            let result = tower
                .run(&mut self.context, &self.weights, patches, false)
                .map(|(rows, _)| rows);
            return self.image_unless_gpu_fault(result);
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::Pixtral {
            let tower = self.pixtral_vision.as_mut().expect("opened just above");
            let result = tower
                .run(&mut self.context, &self.weights, patches, false)
                .map(|(rows, _)| rows);
            return self.image_unless_gpu_fault(result);
        }
        let tower = self.clip_vision.as_mut().expect("opened just above");
        let result = tower
            .run(&mut self.context, &self.weights, patches, false)
            .map(|(rows, _)| rows);
        self.image_unless_gpu_fault(result)
    }

    /// [`Self::encode_image_clip`] plus the residual stream at three points,
    /// for the cross-engine parity gate. Diagnostic: the ordinary entry point
    /// pays none of the three readbacks.
    pub fn encode_image_clip_with_stages(
        &mut self,
        patches: &turbospark_vision_io::ClipPatches,
    ) -> Result<(Vec<u16>, crate::vision::ClipStages), RealForwardError> {
        self.open_clip_tower()?;
        let result = if self.arch.vision.tower == model_io::VisionTowerKind::SigLipOv {
            let tower = self.onevision_vision.as_mut().expect("opened just above");
            tower.run(&mut self.context, &self.weights, patches, true)
        } else if self.arch.vision.tower == model_io::VisionTowerKind::Pixtral {
            let tower = self.pixtral_vision.as_mut().expect("opened just above");
            tower.run(&mut self.context, &self.weights, patches, true)
        } else {
            let tower = self.clip_vision.as_mut().expect("opened just above");
            tower.run(&mut self.context, &self.weights, patches, true)
        };
        let (rows, stages) = self.image_unless_gpu_fault(result)?;
        Ok((rows, stages.expect("requested just above")))
    }

    fn open_clip_tower(&mut self) -> Result<(), RealForwardError> {
        if self.arch.vision.tower == model_io::VisionTowerKind::Pixtral
            && self.arch.vision.is_active()
        {
            if self.pixtral_vision.is_none() {
                self.pixtral_vision = Some(match &self.vision_sidecar_dir {
                    Some(dir) => crate::vision::pixtral::PixtralVisionTower::open_with_sidecar(
                        dir,
                        &self.context,
                        &self.arch,
                    )?,
                    None => crate::vision::pixtral::PixtralVisionTower::open(
                        &self.install_dir,
                        &self.context,
                        &self.index,
                        &self.arch,
                    )?,
                });
            }
            return Ok(());
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::SigLipOv
            && self.arch.vision.is_active()
        {
            if self.onevision_vision.is_none() {
                self.onevision_vision = Some(match &self.vision_sidecar_dir {
                    Some(dir) => crate::vision::onevision::OneVisionTower::open_with_sidecar(
                        dir,
                        &self.context,
                        &self.arch,
                    )?,
                    None => crate::vision::onevision::OneVisionTower::open(
                        &self.install_dir,
                        &self.context,
                        &self.weights,
                        &self.index,
                        &self.arch,
                    )?,
                });
            }
            return Ok(());
        }
        if !matches!(
            self.arch.vision.tower,
            model_io::VisionTowerKind::Clip | model_io::VisionTowerKind::ClipNext
        ) || !self.arch.vision.is_active()
        {
            return Err(RealForwardError::Unsupported(
                "this install declares no CLIP, Pixtral or OneVision vision tower".to_string(),
            ));
        }
        if self.clip_vision.is_none() {
            self.clip_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::clip::ClipVisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::clip::ClipVisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        Ok(())
    }

    /// `(marker, fill)` for a DeepSeek-VL2 prompt, or `None` when this
    /// install's tower is not a SigLIP one.
    ///
    /// `marker` is `<image>`'s id (128815). The expanded run is filled with
    /// the marker itself: the trunk's table has 129,280 rows, so the id is in
    /// range and its lookup is replaced by the injected row anyway.
    pub fn siglip_image_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        if !(v.is_active() && v.tower == model_io::VisionTowerKind::SigLip) {
            return None;
        }
        let marker = v.image_token_id as i32;
        let fill = if i64::from(marker) < self.arch.vocab_size {
            marker
        } else {
            0
        };
        Some((marker, fill))
    }

    /// Encode one image through this install's SigLIP tower
    /// (`docs/DEEPSEEK_VL2_VISION_PHASE0.md`): `[image_tokens, text_hidden]`
    /// FP16 bits, the whole run that replaces the placeholders (projector
    /// rows with the learned newline and separator rows interleaved).
    ///
    /// The tower opens lazily on the first image, from the attached sidecar
    /// when there is one and from the install otherwise. Inject the rows with
    /// [`Self::set_prompt_vision_flat`].
    pub fn encode_image_siglip(
        &mut self,
        tiles: &turbospark_vision_io::DeepseekVl2Tiles,
    ) -> Result<Vec<u16>, RealForwardError> {
        self.open_siglip_tower()?;
        let tower = self.siglip_vision.as_mut().expect("opened just above");
        let result = tower
            .run(&mut self.context, &self.weights, tiles, false)
            .map(|(rows, _)| rows);
        self.image_unless_gpu_fault(result)
    }

    /// [`Self::encode_image_siglip`] plus the residual stream at the points the
    /// cross-engine gate compares. Diagnostic: the ordinary entry point pays
    /// none of the readbacks.
    pub fn encode_image_siglip_with_stages(
        &mut self,
        tiles: &turbospark_vision_io::DeepseekVl2Tiles,
    ) -> Result<(Vec<u16>, crate::vision::SiglipStages), RealForwardError> {
        self.open_siglip_tower()?;
        let tower = self.siglip_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, tiles, true);
        let (rows, stages) = self.image_unless_gpu_fault(result)?;
        Ok((rows, stages.expect("requested just above")))
    }

    fn open_siglip_tower(&mut self) -> Result<(), RealForwardError> {
        if self.arch.vision.tower != model_io::VisionTowerKind::SigLip
            || !self.arch.vision.is_active()
        {
            return Err(RealForwardError::Unsupported(
                "this install declares no SigLIP vision tower".to_string(),
            ));
        }
        if self.siglip_vision.is_none() {
            self.siglip_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::siglip::SiglipVisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::siglip::SiglipVisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        Ok(())
    }

    /// `(marker, fill)` for a DeepSeek-OCR prompt, or `None` when this
    /// install's tower is not a DeepSeek-OCR one. The same shape and rule as
    /// [`Self::siglip_image_ids`]: the marker is `<image>`'s id (128815) and
    /// the expanded run is filled with it, its lookup replaced by the
    /// injected row.
    pub fn deepseek_ocr_image_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        if !(v.is_active() && v.tower == model_io::VisionTowerKind::DeepseekOcr) {
            return None;
        }
        let marker = v.image_token_id as i32;
        let fill = if i64::from(marker) < self.arch.vocab_size {
            marker
        } else {
            0
        };
        Some((marker, fill))
    }

    /// Encode one image through this install's DeepSeek-OCR tower
    /// (`docs/DEEPSEEK_OCR_VISION_PHASE0.md`): `[273, text_hidden]` FP16 bits,
    /// the whole run that replaces the placeholders (sixteen rows of sixteen
    /// projected features each closed by the learned newline row, then the
    /// view separator).
    ///
    /// The tower opens lazily on the first image, from the attached sidecar
    /// when there is one and from the install otherwise. Inject the rows with
    /// [`Self::set_prompt_vision_flat`].
    pub fn encode_image_deepseek_ocr(
        &mut self,
        view: &turbospark_vision_io::DeepseekOcrView,
    ) -> Result<Vec<u16>, RealForwardError> {
        self.open_deepseek_ocr_tower()?;
        let tower = self
            .deepseek_ocr_vision
            .as_mut()
            .expect("opened just above");
        let result = tower
            .run(&mut self.context, &self.weights, view, false)
            .map(|(rows, _)| rows);
        self.image_unless_gpu_fault(result)
    }

    /// [`Self::encode_image_deepseek_ocr`] plus the residual stream at the
    /// points the real-tower parity test compares. Diagnostic: the ordinary
    /// entry point pays none of the readbacks.
    pub fn encode_image_deepseek_ocr_with_stages(
        &mut self,
        view: &turbospark_vision_io::DeepseekOcrView,
    ) -> Result<(Vec<u16>, crate::vision::DeepseekOcrStages), RealForwardError> {
        self.open_deepseek_ocr_tower()?;
        let tower = self
            .deepseek_ocr_vision
            .as_mut()
            .expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, view, true);
        let (rows, stages) = self.image_unless_gpu_fault(result)?;
        Ok((rows, stages.expect("requested just above")))
    }

    fn open_deepseek_ocr_tower(&mut self) -> Result<(), RealForwardError> {
        if self.arch.vision.tower != model_io::VisionTowerKind::DeepseekOcr
            || !self.arch.vision.is_active()
        {
            return Err(RealForwardError::Unsupported(
                "this install declares no DeepSeek-OCR vision tower".to_string(),
            ));
        }
        if self.deepseek_ocr_vision.is_none() {
            self.deepseek_ocr_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => {
                    crate::vision::deepseek_ocr::DeepseekOcrVisionTower::open_with_sidecar(
                        dir,
                        &self.context,
                        &self.arch,
                    )?
                }
                None => crate::vision::deepseek_ocr::DeepseekOcrVisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        Ok(())
    }

    /// Hand this runner one prompt's CLIP image rows: one `[span.len,
    /// text_hidden]` FP16 row set per placeholder run, in prompt order. The
    /// next prefill writes them in place of the placeholders' embeddings.
    ///
    /// Positions are the plain token index (LLaVA has no mRoPE), so the
    /// trunk's rotary stays on its ordinary kernel; the injection is the
    /// embedding blit alone and attention over the image run is causal like
    /// any other text. The same lifetime and prefix-taint rules as
    /// [`Self::set_prompt_vision`].
    pub fn set_prompt_vision_flat(
        &mut self,
        images: &[Vec<u16>],
        spans: &[turbospark_vision_io::ImageSpan],
        prompt_len: usize,
    ) -> Result<(), RealForwardError> {
        let tower = self.arch.vision.tower;
        if !matches!(
            tower,
            model_io::VisionTowerKind::Clip
                | model_io::VisionTowerKind::ClipNext
                | model_io::VisionTowerKind::Pixtral
                | model_io::VisionTowerKind::SigLip
                | model_io::VisionTowerKind::DeepseekOcr
                | model_io::VisionTowerKind::SigLipOv
                | model_io::VisionTowerKind::Inkling2
                | model_io::VisionTowerKind::InternViT
                | model_io::VisionTowerKind::SigLipNaViT
                | model_io::VisionTowerKind::MageVit
        ) {
            return Err(RealForwardError::Unsupported(
                "set_prompt_vision_flat needs a CLIP, Pixtral, SigLIP, OneVision, DeepSeek-OCR, \
                 Inkling 2, InternViT, siglip_navit or mage_vit vision tower"
                    .to_string(),
            ));
        }
        let hidden = self.arch.hidden_size as usize;
        // Pixtral's prompt has one span per patch ROW (the break and end tokens
        // between rows keep their own embeddings), while the tower returns an
        // image's rows whole: split them across the spans in order.
        let rows_by_span;
        let images = if tower == model_io::VisionTowerKind::Pixtral {
            rows_by_span = crate::vision::pixtral::split_rows_by_span(images, spans, hidden)?;
            &rows_by_span[..]
        } else {
            images
        };
        self.prompt_vision = Some(crate::vision::PromptVision::flat(
            images, spans, prompt_len, hidden,
        )?);
        self.kv_prefix.taint_on_record();
        Ok(())
    }

    /// `(image_start, image_end)` for a tower whose chat template renders a
    /// BARE placeholder per image, or `None` when the template renders the
    /// markers itself.
    ///
    /// Muse-Glimmer's template emits only `<|patch|>`; its processor wraps the
    /// expanded run in `<|image_start|>` and `<|image_end|>`, so a front end
    /// has to do that wrap on the rendered ids before the splice
    /// (`turbospark_vision_io::wrap_bare_image_placeholders`).
    pub fn image_wrap_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower == model_io::VisionTowerKind::MuseGlimmer)
            .then_some((v.vision_start_token_id as i32, v.vision_end_token_id as i32))
    }

    /// The `<IMG_CONTEXT>` id (the manifest's `image_token_id`) for an
    /// InternViT install, or `None` when its tower is not an InternViT one.
    ///
    /// `<img>` / `</img>` are not returned: they are tokenizer-resolved rather
    /// than config-declared (the manifest records zero), so `attach_internvl`
    /// resolves them by token text. The span the expansion builds is
    /// `[img_start] + [img_context] * count + [img_end]`.
    pub fn internvl_image_ids(&self) -> Option<i32> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower == model_io::VisionTowerKind::InternViT)
            .then_some(v.image_token_id as i32)
    }

    /// Encode one image through this install's InternViT tower
    /// (`docs/INTERNVL_VISION_PHASE0.md`): `[total_tokens, text_hidden]` FP16
    /// bits, every tile's projector rows in tile order, the whole run that
    /// replaces the `<IMG_CONTEXT>` placeholders between one `<img>` and
    /// `</img>` pair. Inject the rows with [`Self::set_prompt_vision_flat`].
    ///
    /// Combined installs only: the sidecar pairing record names no InternViT
    /// kind yet, so an attached sidecar is refused by name rather than opened
    /// against the wrong weights.
    pub fn encode_image_internvl(
        &mut self,
        tiles: &turbospark_vision_io::InternVlTiles,
    ) -> Result<Vec<u16>, RealForwardError> {
        if self.arch.vision.tower != model_io::VisionTowerKind::InternViT
            || !self.arch.vision.is_active()
        {
            return Err(RealForwardError::Unsupported(
                "this install declares no InternViT vision tower".to_string(),
            ));
        }
        if self.vision_sidecar_dir.is_some() {
            return Err(RealForwardError::Unsupported(
                "an internvit vision tower cannot run from a sidecar yet".to_string(),
            ));
        }
        if self.internvl_vision.is_none() {
            self.internvl_vision = Some(crate::vision::internvl::InternVlVisionTower::open(
                &self.install_dir,
                &self.context,
                &self.weights,
                &self.index,
                &self.arch,
            )?);
        }
        let tower = self.internvl_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, tiles);
        self.image_unless_gpu_fault(result)
    }

    /// The text each image part must become before this install's template
    /// renders, or `None` when its template walks content parts itself. Every
    /// front end hands it to `MfTokenizer::set_image_part_marker` at open.
    pub fn image_part_marker(&self) -> Option<&'static str> {
        self.internvl_image_ids()
            .map(|_| turbospark_vision_io::INTERNVL_IMAGE_MARKER_TEXT)
    }

    /// This InternViT install's prompt layout: the processor settings beside
    /// the tower (reference defaults when the file is absent) and the span ids.
    ///
    /// `<IMG_CONTEXT>` is checked against the manifest's id and `<img>` /
    /// `</img>` are looked up by text, so both callbacks come from the
    /// tokenizer: this crate holds none. A sidecar is refused by name.
    pub fn internvl_layout(
        &self,
        token_id: &dyn Fn(&str) -> Option<i32>,
        token_text: &dyn Fn(i32) -> Option<String>,
    ) -> Result<turbospark_vision_io::InternVlLayout, RealForwardError> {
        let bad = RealForwardError::Unsupported;
        let context = self.internvl_image_ids().ok_or_else(|| {
            bad("this install's vision tower is not an InternViT one".to_string())
        })?;
        if self.vision_sidecar_dir.is_some() {
            return Err(bad(
                "an internvit vision tower cannot run from a sidecar yet".to_string(),
            ));
        }
        if token_text(context).as_deref() != Some("<IMG_CONTEXT>") {
            return Err(bad(format!(
                "token id {context} is {:?} in this tokenizer but the InternViT prompt layout \
                 needs \"<IMG_CONTEXT>\"",
                token_text(context)
            )));
        }
        let end_of = |text: &str| {
            token_id(text).ok_or_else(|| {
                bad(format!(
                    "this tokenizer has no {text} token, which the InternViT span needs"
                ))
            })
        };
        let (img_start, img_end) = (end_of("<img>")?, end_of("</img>")?);
        let path = self.vision_dir().join("preprocessor_config.json");
        let params = match std::fs::read_to_string(&path) {
            Ok(json) => turbospark_vision_io::InternVlParams::from_preprocessor_config_json(&json)
                .map_err(|e| bad(format!("{}: {e}", path.display())))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
            Err(e) => return Err(bad(format!("{}: {e}", path.display()))),
        };
        // (tile / patch)^2 = position rows - 1. A disagreement is a
        // config/preprocessor mismatch, refused here rather than in the tower.
        let v = &self.arch.vision;
        let side = ((v.num_position_embeddings - 1) as f64).sqrt().round() as i64;
        let want_tile = side * v.patch_size;
        if v.patch_size != 14 || params.tile as i64 != want_tile {
            return Err(bad(format!(
                "{}: a {}-pixel tile against patch {} and a {}-row position table wants tile {}; \
                 the two describe different checkpoints",
                path.display(),
                params.tile,
                v.patch_size,
                v.num_position_embeddings,
                want_tile
            )));
        }
        Ok(turbospark_vision_io::InternVlLayout {
            params,
            patch: v.patch_size as usize,
            merge: (v.spatial_merge_size as usize).max(1),
            context,
            img_start,
            img_end,
        })
    }

    /// Run the InternViT tower over preprocessed images and set the injection
    /// map for the already-expanded prompt, one span per image.
    pub fn set_prompt_internvl(
        &mut self,
        images: &[turbospark_vision_io::InternVlTiles],
        spans: &[turbospark_vision_io::ImageSpan],
        prompt_len: usize,
    ) -> Result<(), RealForwardError> {
        let bad = RealForwardError::Unsupported;
        if images.len() != spans.len() {
            return Err(bad(format!(
                "{} image(s) against {} placeholder span(s)",
                images.len(),
                spans.len()
            )));
        }
        let out_hidden = self.arch.vision.out_hidden_size as usize;
        let mut rows = Vec::with_capacity(images.len());
        for (i, (tiles, span)) in images.iter().zip(spans).enumerate() {
            let encoded = self.encode_image_internvl(tiles)?;
            if encoded.len() != span.len * out_hidden {
                return Err(bad(format!(
                    "image {}: the tower produced {} row values against the {} tokens the \
                     expansion reserved",
                    i + 1,
                    encoded.len(),
                    span.len
                )));
            }
            rows.push(encoded);
        }
        self.set_prompt_vision_flat(&rows, spans, prompt_len)
    }

    /// One InternVL turn, end to end (`docs/INTERNVL_VISION_PHASE0.md`): tile
    /// each decoded image, expand each rendered marker into
    /// `<img> <IMG_CONTEXT>... </img>`, run the tower and set the injection
    /// map. Returns the expanded ids to prefill. `images` are
    /// `(label for errors, pixels)`.
    pub fn attach_internvl(
        &mut self,
        layout: &turbospark_vision_io::InternVlLayout,
        rendered: &[i32],
        images: &[(String, turbospark_vision_io::Rgb8Image)],
    ) -> Result<Vec<i32>, RealForwardError> {
        let bad = RealForwardError::Unsupported;
        let mut prepared = Vec::with_capacity(images.len());
        for (label, image) in images {
            prepared.push(
                turbospark_vision_io::internvl_preprocess(image, layout.patch, &layout.params)
                    .map_err(|e| bad(format!("{label}: {e}")))?,
            );
        }
        let counts: Vec<usize> = prepared
            .iter()
            .map(|t| t.tiles * layout.tokens_per_tile())
            .collect();
        let (expanded, spans) = layout.expand(rendered, &counts).map_err(|e| {
            bad(format!(
                "cannot place {} image(s) in this prompt: {e}",
                images.len()
            ))
        })?;
        self.set_prompt_internvl(&prepared, &spans, expanded.len())?;
        Ok(expanded)
    }

    /// The `<image>` id (the manifest's `image_token_id`) for an Idefics3 /
    /// SmolVLM install, or `None` when its tower is another kind.
    pub fn idefics3_image_ids(&self) -> Option<i32> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower == model_io::VisionTowerKind::SigLipNaViT)
            .then_some(v.image_token_id as i32)
    }

    /// Encode one image through this install's Idefics3 / SmolVLM tower
    /// (`docs/IDEFICS3_VISION_PHASE0.md`): `[frames * tokens, text_hidden]`
    /// FP16 bits in frame order. Each frame replaces its own `<image>` run,
    /// so hand [`Self::set_prompt_vision_flat`] one slice per span.
    ///
    /// Combined installs only: a sidecar is refused by name.
    pub fn encode_image_idefics3(
        &mut self,
        tiles: &turbospark_vision_io::Idefics3Tiles,
    ) -> Result<Vec<u16>, RealForwardError> {
        if self.idefics3_image_ids().is_none() {
            return Err(RealForwardError::Unsupported(
                "this install declares no siglip_navit vision tower".to_string(),
            ));
        }
        if self.vision_sidecar_dir.is_some() {
            return Err(RealForwardError::Unsupported(
                "a siglip_navit vision tower cannot run from a sidecar yet".to_string(),
            ));
        }
        if self.idefics3_vision.is_none() {
            self.idefics3_vision = Some(crate::vision::idefics3::Idefics3VisionTower::open(
                &self.install_dir,
                &self.context,
                &self.index,
                &self.arch,
            )?);
        }
        let tower = self.idefics3_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, tiles);
        self.image_unless_gpu_fault(result)
    }

    /// One Idefics3 / SmolVLM turn, end to end: read the processor settings
    /// beside the tower, tile each decoded image, expand each rendered
    /// `<image>` into the reference's tile spans, run the tower and set the
    /// injection map. Returns the expanded ids to prefill.
    ///
    /// `fake_id` is the tokenizer's `<fake_token_around_image>`; `encode`
    /// tokenizes one literal separator (`<global-img>`, a row tag, newlines)
    /// without BOS. Both come from the caller because this crate holds no
    /// tokenizer. `images` are `(label for errors, pixels)`.
    pub fn attach_idefics3<E: std::fmt::Display>(
        &mut self,
        rendered: &[i32],
        fake_id: i32,
        images: &[(String, turbospark_vision_io::Rgb8Image)],
        encode: impl FnMut(&str) -> Result<Vec<i32>, E>,
    ) -> Result<Vec<i32>, RealForwardError> {
        let bad = RealForwardError::Unsupported;
        let image_id = self
            .idefics3_image_ids()
            .ok_or_else(|| bad("this install declares no siglip_navit vision tower".to_string()))?;
        let path = self.vision_dir().join("preprocessor_config.json");
        let json =
            std::fs::read_to_string(&path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let params = turbospark_vision_io::Idefics3Params::from_preprocessor_config_json(&json)
            .map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let v = &self.arch.vision;
        let patch = v.patch_size as usize;
        let side = (v.num_position_embeddings as f64).sqrt().round() as usize;
        let merge = (v.spatial_merge_size as usize).max(1);
        if patch == 0 || params.tile / patch != side {
            return Err(bad(format!(
                "{}: a {}-pixel tile against patch {patch} does not give the position \
                 table's {side}-wide grid; the two describe different checkpoints",
                path.display(),
                params.tile
            )));
        }
        let seq_len = (side / merge) * (side / merge);
        let row_values = seq_len * v.out_hidden_size as usize;

        let mut prepared = Vec::with_capacity(images.len());
        for (label, image) in images {
            let tiles = turbospark_vision_io::idefics3_preprocess(image, patch, &params)
                .map_err(|e| bad(format!("{label}: {e}")))?;
            prepared.push((label, tiles));
        }
        let layouts: Vec<(usize, usize)> = prepared.iter().map(|(_, t)| (t.rows, t.cols)).collect();
        let (expanded, spans) = turbospark_vision_io::idefics3_expand_prompt(
            rendered, image_id, fake_id, &layouts, seq_len, encode,
        )
        .map_err(|e| {
            bad(format!(
                "cannot place {} image(s) in this prompt: {e}",
                images.len()
            ))
        })?;
        // One row slice per frame, in the spans' order.
        let mut frames = Vec::with_capacity(spans.len());
        for (label, tiles) in &prepared {
            let rows = self.encode_image_idefics3(tiles)?;
            if rows.len() != tiles.frames * row_values {
                return Err(bad(format!(
                    "{label}: the tower produced {} row values for {} frame(s) of {seq_len} \
                     tokens",
                    rows.len(),
                    tiles.frames
                )));
            }
            frames.extend(rows.chunks_exact(row_values).map(<[u16]>::to_vec));
        }
        self.set_prompt_vision_flat(&frames, &spans, expanded.len())?;
        Ok(expanded)
    }

    /// The three ids a Gemma 4 image occupies in a prompt, read off the
    /// install, or `None` when its tower is neither the Gemma 4 one nor the
    /// `gemma4_unified` embedder.
    pub fn gemma4_image_ids(&self) -> Option<turbospark_vision_io::Gemma4ImageIds> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower.is_gemma4_trunk()).then_some(
            turbospark_vision_io::Gemma4ImageIds {
                boi: v.vision_start_token_id as i32,
                image: v.image_token_id as i32,
                eoi: v.vision_end_token_id as i32,
            },
        )
    }

    /// `(content_image, placeholder)` for an Inkling 2 prompt, read off the
    /// install (or the attached sidecar), or `None` when this tower is not an
    /// Inkling 2 one. The template renders `<|content_image|>` and one
    /// placeholder per image; the front end expands the placeholder to one id
    /// per 40 px tile (`turbospark_vision_io::inkling2_expand_image_placeholders`).
    pub fn inkling2_image_ids(&self) -> Option<(i32, i32)> {
        let v = &self.arch.vision;
        (v.is_active() && v.tower == model_io::VisionTowerKind::Inkling2)
            .then_some((v.vision_start_token_id as i32, v.image_token_id as i32))
    }

    /// Encode one image through the Inkling 2 tower
    /// (`docs/INKLING2_VISION_PHASE0.md`): `[tiles, text_hidden]` FP16 rows in
    /// tile raster order, injected with [`Self::set_prompt_vision_flat`].
    pub fn encode_image_inkling2(
        &mut self,
        patches: &turbospark_vision_io::Inkling2Patches,
    ) -> Result<crate::vision::VisionEmbedding, RealForwardError> {
        self.encode_image_inkling2_inner(patches, None)
            .map(|(e, _)| e)
    }

    /// [`Self::encode_image_inkling2`] plus the residual stream after the
    /// patch embedding, the first block and the last, for the parity gate.
    pub fn encode_image_inkling2_with_stages(
        &mut self,
        patches: &turbospark_vision_io::Inkling2Patches,
    ) -> Result<(crate::vision::VisionEmbedding, crate::vision::VisionStages), RealForwardError>
    {
        let (e, s) = self
            .encode_image_inkling2_inner(patches, Some(crate::vision::VisionStages::default()))?;
        Ok((e, s.expect("requested just above")))
    }

    /// The whole Inkling 2 image path for a rendered prompt, shared by the
    /// CLI, the server and the FFI: preprocess each image (capped at
    /// `max_tokens` tiles), expand each rendered placeholder to one id per
    /// tile, encode, and inject. Returns the ids to prefill. `rendered` holds
    /// one `<|content_image|><|unused_200054|>` per image, in order.
    pub fn attach_inkling2_images(
        &mut self,
        rendered: &[i32],
        images: &[turbospark_vision_io::Rgb8Image],
        max_tokens: usize,
    ) -> Result<Vec<i32>, RealForwardError> {
        let (content, placeholder) = self.inkling2_image_ids().ok_or_else(|| {
            RealForwardError::Unsupported(
                "this install's vision tower is not an Inkling 2 one".to_string(),
            )
        })?;
        // The expander keys on the vision-io constants; an install that
        // declares other ids is a checkpoint this port has not read.
        if (content, placeholder)
            != (
                turbospark_vision_io::INKLING2_CONTENT_IMAGE_ID,
                turbospark_vision_io::INKLING2_IMAGE_TOKEN_ID,
            )
        {
            return Err(RealForwardError::Unsupported(format!(
                "this Inkling 2 tower declares image ids ({content}, {placeholder}); the \
                 template this port read renders ({}, {})",
                turbospark_vision_io::INKLING2_CONTENT_IMAGE_ID,
                turbospark_vision_io::INKLING2_IMAGE_TOKEN_ID
            )));
        }
        let mut patches = Vec::with_capacity(images.len());
        for (i, image) in images.iter().enumerate() {
            patches.push(
                turbospark_vision_io::inkling2_preprocess(image, max_tokens)
                    .map_err(|e| RealForwardError::Unsupported(format!("image {i}: {e}")))?,
            );
        }
        let counts: Vec<usize> = patches.iter().map(|p| p.tokens()).collect();
        let (expanded, spans) = turbospark_vision_io::inkling2_expand_image_placeholders(
            rendered, &counts,
        )
        .map_err(|e| {
            RealForwardError::Unsupported(format!(
                "cannot place {} image(s) in this prompt: {e}; the template renders one \
                         <|content_image|><|unused_200054|> per image part",
                images.len()
            ))
        })?;
        let mut rows = Vec::with_capacity(patches.len());
        for p in &patches {
            rows.push(self.encode_image_inkling2(p)?.rows);
        }
        self.set_prompt_vision_flat(&rows, &spans, expanded.len())?;
        Ok(expanded)
    }

    fn encode_image_inkling2_inner(
        &mut self,
        patches: &turbospark_vision_io::Inkling2Patches,
        capture: Option<crate::vision::VisionStages>,
    ) -> Result<
        (
            crate::vision::VisionEmbedding,
            Option<crate::vision::VisionStages>,
        ),
        RealForwardError,
    > {
        if self.arch.vision.tower != model_io::VisionTowerKind::Inkling2
            || !self.arch.vision.is_active()
        {
            return Err(RealForwardError::Unsupported(
                "this install declares no inkling2 vision tower; attach the \
                 inkling2-mini-vision-tower sidecar"
                    .to_string(),
            ));
        }
        if self.inkling2_vision.is_none() {
            self.inkling2_vision = Some(match &self.vision_sidecar_dir {
                Some(dir) => crate::vision::inkling2::Inkling2VisionTower::open_with_sidecar(
                    dir,
                    &self.context,
                    &self.arch,
                )?,
                None => crate::vision::inkling2::Inkling2VisionTower::open(
                    &self.install_dir,
                    &self.context,
                    &self.weights,
                    &self.index,
                    &self.arch,
                )?,
            });
        }
        let tower = self.inkling2_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, patches, capture);
        self.image_unless_gpu_fault(result)
    }

    /// Encode one image through this install's Gemma 4 tower
    /// (`docs/GEMMA4_VISION_PHASE0.md`): `[soft_tokens, text_hidden]` FP16
    /// bits, the rows that replace the image placeholder's embeddings.
    ///
    /// [`Self::set_prompt_vision_gemma4`] injects the rows and
    /// `prefill_chunk` runs each image span with the sliding layers'
    /// bidirectional mask. Sidecars are refused until the sidecar path
    /// learns this tower's residents.
    ///
    /// A `gemma4_unified` install takes the same patches: its 48 px model
    /// patch is one 3 x 3 pooling block of them, regrouped here.
    pub fn encode_image_gemma4(
        &mut self,
        patches: &turbospark_vision_io::Gemma4Patches,
    ) -> Result<Vec<u16>, RealForwardError> {
        if !self.arch.vision.tower.is_gemma4_trunk() || !self.arch.vision.is_active() {
            return Err(RealForwardError::Unsupported(
                "this install declares no gemma4 vision tower".to_string(),
            ));
        }
        if self.vision_sidecar_dir.is_some() {
            return Err(RealForwardError::Unsupported(
                "a gemma4 vision tower cannot run from a sidecar yet".to_string(),
            ));
        }
        if self.arch.vision.tower == model_io::VisionTowerKind::Gemma4Unified {
            if self.gemma4_unified_vision.is_none() {
                self.gemma4_unified_vision =
                    Some(crate::vision::gemma4_unified::Gemma4UnifiedEmbedder::open(
                        &self.install_dir,
                        &self.context,
                        &self.arch,
                    )?);
            }
            let embedder = self
                .gemma4_unified_vision
                .as_mut()
                .expect("opened just above");
            let result = embedder.run(&mut self.context, patches);
            return self.image_unless_gpu_fault(result);
        }
        if self.gemma4_vision.is_none() {
            self.gemma4_vision = Some(crate::vision::gemma4::Gemma4VisionTower::open(
                &self.install_dir,
                &self.context,
                &self.weights,
                &self.index,
                &self.arch,
            )?);
        }
        let tower = self.gemma4_vision.as_mut().expect("opened just above");
        let result = tower.run(&mut self.context, &self.weights, patches);
        self.image_unless_gpu_fault(result)
    }
}

/// Refuses the qwen tower's paths (`encode_image`, `set_prompt_vision`'s
/// tower) on an install whose tower is another kind. `crate::vision`'s
/// weights tables, kernels and injection are that tower's; running a Gemma 4
/// install through them would answer about an image the model never saw.
fn qwen_tower_only(vision: &model_io::VisionConfig) -> Result<(), RealForwardError> {
    match vision.tower {
        model_io::VisionTowerKind::QwenSiglip => Ok(()),
        model_io::VisionTowerKind::MuseGlimmer => Err(RealForwardError::Unsupported(
            "this install's vision tower is muse_glimmer; it opens through encode_image, \
             which routes to the Muse-Glimmer tower"
                .to_string(),
        )),
        model_io::VisionTowerKind::Qwen25Vl => Err(RealForwardError::Unsupported(
            "this install's vision tower is qwen25_vl; it opens through encode_image, which \
             routes to the Qwen2.5-VL tower"
                .to_string(),
        )),
        model_io::VisionTowerKind::Qwen2Vl => Err(RealForwardError::Unsupported(
            "this install's vision tower is qwen2_vl; it opens through encode_image, which \
             routes to the Qwen2-VL tower"
                .to_string(),
        )),
        other => Err(RealForwardError::Unsupported(format!(
            "this install's vision tower is {}; encode its images with \
             encode_image_gemma4 / encode_image_clip and inject them with \
             set_prompt_vision_gemma4 / set_prompt_vision_flat",
            other.as_str()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_qwen_tower_path_refuses_a_gemma4_tower_by_name() {
        let mut v = model_io::VisionConfig::NONE;
        v.depth = 27;
        assert!(qwen_tower_only(&v).is_ok());
        v.tower = model_io::VisionTowerKind::Gemma4;
        let err = qwen_tower_only(&v).unwrap_err().to_string();
        assert!(err.contains("encode_image_gemma4"), "{err}");
    }
}
