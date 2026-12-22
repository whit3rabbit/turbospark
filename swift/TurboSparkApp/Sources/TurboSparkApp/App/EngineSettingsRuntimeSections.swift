import SwiftUI
import TurboSpark

/// The Engine pane's runtime sections: reasoning, guardrails, speculation,
/// KV-cache width and the in-process server. One computed property per
/// `Section` for the type-checker reason spelled out above
/// `EngineSettingsPaneView.body`; a separate file only to keep each one
/// readable.
extension EngineSettingsPaneView {
    var reasoningEffortSection: some View {
        Section(header: Text("Thinking & Reasoning Effort", bundle: .module)) {
            AppPicker(selection: Binding(
                get: { model.reasoning },
                set: { model.setReasoning($0) }
            )) {
                // With a model loaded this is that checkpoint's own set.
                // With none it is the union, because this is the default
                // a FUTURE model inherits and clamping it to nothing
                // would leave a picker with one entry.
                ForEach(model.session == nil
                        ? GenerateOptions.Reasoning.allCases
                        : model.availableReasoningLevels) { level in
                    Text(LocalizedStringKey(model.reasoningLabel(for: level)), bundle: .module).tag(level)
                }
            } label: { Text("Default Reasoning Level", bundle: .module) }
            .settingsControl("Default Reasoning Level", pane: .engine, timing: .nextTurn)
            .pickerStyle(.menu)

            Text("Controls internal chain-of-thought depth. The accepted levels belong to each checkpoint's own chat template, not to this app: Qwen 3.8 tops out at Extra High and refuses High, while gpt-oss is the other way round. A level a model cannot express is clamped to its nearest one on load, and your choice is remembered per model.", bundle: .module)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
        }
    }

    var guardrailsSection: some View {
        Section(header: Text("Forge Tool-Call Guardrails", bundle: .module)) {
            AppPicker(selection: $model.guardrailsMode) {
                ForEach(AppGuardrailsMode.allCases) { mode in
                    Text(LocalizedStringKey(mode.label), bundle: .module).tag(mode)
                }
            } label: { Text("Guardrails Mode", bundle: .module) }
            .settingsControl("Guardrails Mode", pane: .engine, timing: .nextTurn)
            .pickerStyle(.menu)
            .onChange(of: model.guardrailsMode) { _, _ in
                model.persistSettings()
            }

            Text(LocalizedStringKey(model.guardrailsMode.descriptionText), bundle: .module)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
        }
    }

    var speculationSection: some View {
        Section(header: Text("Speculative Decoding", bundle: .module)) {
            AppPicker(selection: $model.runtimeOptions.speculation) {
                ForEach(AppSpeculationOption.allCases) { opt in
                    Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
                }
            } label: { Text("Speculation Mode", bundle: .module) }
            .settingsControl("Speculation Mode", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.speculation) { _, _ in
                model.persistSettingsDebounced()
            }

            if model.runtimeOptions.speculation != .off {
                AppPicker(selection: $model.runtimeOptions.speculativeDrafter) {
                    ForEach(AppSpeculativeDrafterOption.allCases) { drafter in
                        Text(LocalizedStringKey(drafter.menuLabel), bundle: .module).tag(drafter)
                    }
                } label: { Text("Speculative Drafter", bundle: .module) }
                .settingsControl("Speculative Drafter", pane: .engine, timing: .modelReload)
                .pickerStyle(.menu)
                .onChange(of: model.runtimeOptions.speculativeDrafter) { _, _ in
                    model.persistSettingsDebounced()
                }

                int4StripsRows
            }
        }
    }

    /// Beside the drafter it serves. The outcome is the loaded session's own
    /// report, like the KV width's below.
    @ViewBuilder
    private var int4StripsRows: some View {
        AppPicker(selection: $model.runtimeOptions.int4Strips) {
            ForEach(AppInt4StripsOption.allCases) { opt in
                Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
            }
        } label: { Text("Faster DFlash2 Weights", bundle: .module) }
        .settingsControl("Faster DFlash2 Weights", pane: .engine, timing: .modelReload)
        .pickerStyle(.menu)
        .onChange(of: model.runtimeOptions.int4Strips) { _, _ in
            model.persistSettingsDebounced()
        }

        if let strips = model.session?.info.int4Strips {
            LabeledContent {
                Group {
                    if strips.active {
                        Text("Active", bundle: .module)
                    } else if strips.requested != "off", let reason = strips.reason {
                        HStack(spacing: 4) {
                            Text("Off", bundle: .module)
                            Text(verbatim: "(\(reason))")
                        }
                    } else {
                        Text("Off", bundle: .module)
                    }
                }
                .themedFont(.tiny, systemDesign: .monospaced)
                .foregroundStyle(.appSecondary)
            } label: {
                Text("Resolved", bundle: .module)
            }
        }

        Text("Keeps the weights of a Qwen 3.8 model rearranged in memory so DFlash2 runs faster. This takes as much memory as the model's size, and the model loads more slowly. Auto does it only when Temperature is 0 and enough memory is free as the model loads. Takes effect on the next model load.", bundle: .module)
        .themedFont(.tiny)
        .foregroundStyle(.appSecondary)
    }

    /// **READS BACK WHAT THE LOADED SESSION ACTUALLY RESOLVED, RATHER THAN
    /// RESTATING THE SETTING.** A picker that only
    /// showed the SETTING would look identical whether or not the request
    /// actually reached the engine -- the exact "badge that cannot fail"
    /// shape `swift/CLAUDE.md` Gotcha 22 catalogs. `session.info.kvBits` is
    /// the RESOLVED value (`"off"`, `"4"`, `"3.5 (K3/V4)"`, ...), reported
    /// once at open, so this row can only ever say what actually happened.
    var kvBitsSection: some View {
        Section(header: Text("TurboQuant KV-Cache Quantization", bundle: .module)) {
            AppPicker(selection: $model.runtimeOptions.kvBits) {
                ForEach(AppKvBitsOption.allCases) { opt in
                    Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
                }
            } label: { Text("KV-Cache Width", bundle: .module) }
            .settingsControl("KV-Cache Width", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.kvBits) { _, _ in
                model.persistSettingsDebounced()
            }

            if let info = model.session?.info {
                LabeledContent {
                    // The engine's own token for "not quantized" is the one
                    // word in this readout; the widths are numbers.
                    Group {
                        if info.kvBits == "off" {
                            Text("Off", bundle: .module)
                        } else {
                            Text(verbatim: info.kvBits)
                        }
                    }
                    .themedFont(.tiny, systemDesign: .monospaced)
                    .foregroundStyle(.appSecondary)
                } label: {
                    Text("Resolved", bundle: .module)
                }
            }

            Text("Quantizes the attention KV cache to use less memory at longer contexts. It lowers quality a little and can make long prompts much slower to read. Auto leaves it off. A model that cannot use the chosen width does not open. Takes effect on the next model load.", bundle: .module)
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
        }
    }

    var anePrefillSection: some View {
        Section(header: Text("ANE+Steel Prefill Split", bundle: .module)) {
            AppPicker(selection: $model.runtimeOptions.anePrefill) {
                ForEach(AppAnePrefillOption.allCases) { opt in
                    Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
                }
            } label: { Text("Prefill Mode", bundle: .module) }
            .settingsControl("Prefill Mode", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.anePrefill) { _, _ in
                model.persistSettingsDebounced()
            }

            if let info = model.session?.info {
                LabeledContent {
                    Group {
                        if let ane = info.anePrefill {
                            if ane.active {
                                HStack(spacing: 4) {
                                    Text("Active", bundle: .module)
                                    Text(verbatim: "(ANE+Steel)")
                                }
                            } else if let reason = ane.reason {
                                Text(verbatim: "Off (\(reason))")
                            } else {
                                Text("Off", bundle: .module)
                            }
                        } else {
                            Text("Off", bundle: .module)
                        }
                    }
                    .themedFont(.tiny, systemDesign: .monospaced)
                    .foregroundStyle(.appSecondary)
                } label: {
                    Text("Resolved", bundle: .module)
                }
            }

            Text("Splits prompt prefill projections across the Apple Neural Engine and Metal GPU for dense Qwen models on Apple Silicon M4 or newer. Auto enables the split when supported. Takes effect on the next model load.", bundle: .module)
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
        }
    }

    var expertSlotsWiringSection: some View {
        Section(header: Text("Expert Cache Locking", bundle: .module)) {
            AppPicker(selection: $model.runtimeOptions.expertSlotsWiring) {
                ForEach(AppExpertSlotsWiringOption.allCases) { opt in
                    Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
                }
            } label: { Text("Lock Expert Cache", bundle: .module) }
            .settingsControl("Lock Expert Cache", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.expertSlotsWiring) { _, _ in
                model.persistSettingsDebounced()
            }

            if let wiring = model.session?.info.expertSlotsWiring {
                LabeledContent {
                    Group {
                        if wiring.active {
                            HStack(spacing: 4) {
                                Text("Active", bundle: .module)
                                Text(verbatim: "(\(ByteCountFormatter.string(fromByteCount: Int64(clamping: wiring.wiredBytes), countStyle: .memory)))")
                            }
                        } else if let reason = wiring.reason {
                            HStack(spacing: 4) {
                                Text("Off", bundle: .module)
                                Text(verbatim: "(\(reason))")
                            }
                        } else {
                            Text("Off", bundle: .module)
                        }
                    }
                    .themedFont(.tiny, systemDesign: .monospaced)
                    .foregroundStyle(.appSecondary)
                } label: {
                    Text("Resolved", bundle: .module)
                }
            }

            Text("Locks the expert cache of mixture-of-experts models in memory so macOS cannot compress it. Auto locks a larger cache on models measured to gain from it (Qwen 3.8-Flash-Next) and uses an unlocked cache when macOS will not lock it. Locked memory is unavailable to other apps while the model is loaded. Takes effect on the next model load.", bundle: .module)
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
        }
    }

    @ViewBuilder
    var moePrefillBankSection: some View {
        // `loadableModels`, not `installed`: the toggle takes effect on the next
        // load, so only a model that can load now should bring it on screen.
        if model.session?.info.moePrefillBankSupported == true
            || model.loadableModels.contains(where: {
                ModelFeatureDescriptor.supportsMoEPrefillBank(atInstallPath: $0.path)
            }) {
            Section {
                Toggle(isOn: $model.runtimeOptions.moePrefillBank) {
                    Text("Prefill Expert Cache", bundle: .module)
                }
                .settingsControl("Prefill Expert Cache", pane: .engine, timing: .modelReload)
                .onChange(of: model.runtimeOptions.moePrefillBank) { _, _ in
                    model.persistSettingsDebounced()
                }

                Text("Experimental. Uses extra memory to reduce expert reads on long text prompts when experts are streamed. Takes effect on the next model load.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }
        }
    }

    /// Where routed experts live, and the streamed cache's size beside it,
    /// since mapped residency has no slot cache to size.
    var expertResidencySection: some View {
        Section(header: Text("Expert Residency", bundle: .module)) {
            AppPicker(selection: $model.runtimeOptions.expertResidency) {
                ForEach(AppExpertResidencyOption.allCases) { opt in
                    Text(LocalizedStringKey(opt.menuLabel), bundle: .module).tag(opt)
                }
            } label: { Text("Expert Residency", bundle: .module) }
            .settingsControl("Expert Residency", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.expertResidency) { _, _ in
                model.persistSettingsDebounced()
            }

            ExpertResidencyDetectionRow(path: model.selected?.path)

            // The same engine-owned value set the Inspector offers
            // (`AppRuntimeOptions.allowedSlotCounts`).
            AppPicker(selection: $model.runtimeOptions.expertCacheSlots) {
                ForEach(AppRuntimeOptions.allowedSlotCounts, id: \.self) { slots in
                    Group {
                        if slots == 0 {
                            Text("Auto", bundle: .module)
                        } else {
                            Text("\(slots) slots", bundle: .module)
                        }
                    }
                    .tag(slots)
                }
            } label: { Text("Cache Slots", bundle: .module) }
            .settingsControl("Cache Slots", pane: .engine, timing: .modelReload)
            .pickerStyle(.menu)
            .onChange(of: model.runtimeOptions.expertCacheSlots) { _, _ in
                model.persistSettingsDebounced()
            }

            if let info = model.session?.info, let resolved = info.expertResidency {
                LabeledContent {
                    expertResidencyResolved(info: info, resolved: resolved)
                        .themedFont(.tiny, systemDesign: .monospaced)
                        .foregroundStyle(.appSecondary)
                } label: {
                    Text("Resolved", bundle: .module)
                }
            }

            Text("Where the experts of mixture-of-experts models live while they run. Streamed copies them into a cache in memory, sized by Cache Slots. Mapped reads them in place from the model file, which uses less memory, on models that support it and fit; other models open as Auto. Auto chooses per model. Takes effect on the next model load.", bundle: .module)
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
            Text("Resident copies every expert into GPU memory and routes on the GPU: the fastest choice where a model supports it and the Mac has the memory, and Auto picks it there. Other models open as Auto.", bundle: .module)
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
        }
    }

    /// Which request fell back, as the setting names it now.
    private var unavailableLabel: Text {
        model.runtimeOptions.expertResidency == .resident
            ? Text("Resident unavailable", bundle: .module)
            : Text("Mapped unavailable", bundle: .module)
    }

    /// The loaded model's residency, why a Mapped request opened as Auto, and
    /// an unmeasured-family note when it runs mapped.
    private func expertResidencyResolved(info: SessionInfo, resolved: String) -> some View {
        let fallback = model.expertResidencyFallbacks[info.modelPath]
        let unmeasured = resolved == "mapped"
            && !TurboSparkCapabilities.family(info.family).mappedResidencyMeasured
        let note = AppStrings.localized("Not measured on this model family. It may not improve speed or memory.")
        return HStack(spacing: 4) {
            if resolved == "mapped" {
                Text("Mapped", bundle: .module)
            } else if resolved == "resident" {
                Text("Resident", bundle: .module)
            } else {
                Text("Streamed", bundle: .module)
            }
            switch fallback {
            case .noRoutedExperts?:
                Text(verbatim: "(") + Text("No routed experts", bundle: .module) + Text(verbatim: ")")
            case .unreadable?:
                Text(verbatim: "(") + unavailableLabel + Text(verbatim: ")")
            case .refused(let reason)?:
                Text(verbatim: "(") + unavailableLabel
                    + Text(verbatim: reason.map { ": \($0))" } ?? ")")
            case nil:
                EmptyView()
            }
            if unmeasured {
                Image(systemName: "info.circle")
                    .help(note)
                    .accessibilityLabel(note)
            }
        }
    }

    var inProcessServerSection: some View {
        Section(header: Text("In-Process Server", bundle: .module)) {
            LabeledContent {
                Group {
                    if let name = model.selectedSystemPrompt?.name {
                        Text(name)
                    } else {
                        Text("None", bundle: .module)
                    }
                }
                .themedCode(.small)
                .foregroundStyle(.appSecondary)
            } label: {
                Text("Server Start Prompt", bundle: .module)
            }

            HStack {
                Toggle(isOn: Binding(
                    get: { model.server != nil },
                    set: { $0 ? model.startServer() : model.stopServer() }
                )) {
                    Text("Enable server", bundle: .module)
                }
                .settingsControl("Enable server", pane: .engine, timing: .immediate)
                .disabled(model.session == nil || model.serverBusy)

                if model.serverBusy {
                    ProgressView()
                        .controlSize(.small)
                        .padding(.leading, 4)
                }
            }

            // The switch is off-limits without a model; say why beside it
            // rather than leaving a dimmed control unexplained.
            if model.session == nil && model.server == nil {
                Text("No model loaded.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }

            // Both rows are READ BACK from the running server rather than
            // restated here. The address used to be half asserted (a
            // `127.0.0.1` literal beside the real port) and the auth state
            // was not shown at all, so a key of nothing but spaces trims
            // to empty, starts an unauthenticated server, and looked
            // identical to a key that took.
            if let info = model.serverInfo {
                let rows = ServerStatusRows(info: info, guardrails: model.serverStartedGuardrails)

                LabeledContent {
                    Text(rows.address)
                        .themedCode(.small)
                        .foregroundStyle(.appSecondary)
                        .textSelection(.enabled)
                } label: {
                    Text("Address", bundle: .module)
                }

                LabeledContent {
                    // `authLabel` is one of two fixed English values
                    // ("API key required", "none"), both catalog keys.
                    Text(LocalizedStringKey(rows.authLabel), bundle: .module)
                        .themedFont(.small)
                        .foregroundStyle(rows.authIsWarning ? AnyShapeStyle(.appWarning) : AnyShapeStyle(.appSecondary))
                } label: {
                    Text("Auth", bundle: .module)
                }
            }

            SecureField(text: $model.serverAPIKeyInput, prompt: Text("API key (optional)", bundle: .module)) {
                Text("API key (optional)", bundle: .module)
            }
            .settingsControl("API key (optional)", pane: .engine, timing: .action)
            .disabled(model.server != nil)
            // Without this the key only reached disk on an unrelated save, so a
            // crash before one relaunched the auto-started server with a stale key.
            .onChange(of: model.serverAPIKeyInput) { _, _ in model.persistSettingsDebounced() }

            Text("Serves the currently loaded model over OpenAI- and Anthropic-compatible HTTP endpoints on loopback, sharing the same engine this app's chat uses -- not a second copy of the model. Loading a different model, or unloading, stops the server. Loopback keeps it off the network and NOT off this machine: without an API key, any process running here can reach it.", bundle: .module)
            .themedFont(.small)
            .foregroundStyle(.appSecondary)
        }
    }
}
