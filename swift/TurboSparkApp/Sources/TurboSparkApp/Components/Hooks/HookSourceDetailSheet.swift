import SwiftUI

/// Modal detail sheet matching the Codex modal for inspecting and managing hooks grouped by lifecycle events.
public struct HookSourceDetailSheet: View {
    public let groupID: String
    @ObservedObject var hookStore: AppHookStore = .shared

    @State private var expandedHookIDs: Set<UUID> = []
    @State private var editingHook: AppHookCommand? = nil
    @State private var showingOptionsSheet = false
    @State private var hookPendingDeletion: AppHookCommand? = nil
    @Environment(\.dismiss) private var dismiss

    public init(groupID: String) {
        self.groupID = groupID
    }

    private var currentGroup: AppHookSourceGroup? {
        hookStore.sourceGroups.first(where: { $0.id == groupID })
    }

    public var body: some View {
        VStack(spacing: 0) {
            if let group = currentGroup {
                // Modal Header
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            Image(systemName: "gearshape")
                                .themedFont(.title3)
                                .foregroundStyle(.appSecondary)
                            Text(group.title)
                                .themedFont(.title2, weight: .bold)
                        }
                        Text(group.subtitle)
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)
                    }

                    Spacer()

                    if !group.optionSpecs.isEmpty {
                        Button {
                            showingOptionsSheet = true
                        } label: {
                            Label { Text("Options", bundle: .module) } icon: { Image(systemName: "slider.horizontal.3") }
                        }
                        .appAction(.secondary, size: .small)
                    }

                    AppIconButton("xmark", label: Text("Close", bundle: .module)) {
                        dismiss()
                    }
                    .keyboardShortcut(.cancelAction)
                }
                .padding(.horizontal, 24)
                .padding(.top, 20)
                .padding(.bottom, 14)
                .background(.appPage)

                Divider()

                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        // Review banner if untrusted hooks exist
                        if group.unreviewedCount > 0 {
                            reviewBanner(group: group)
                        }

                        // Event Groups
                        let eventsPresent = Array(Set(group.hooks.map { $0.event })).sorted { $0.rawValue < $1.rawValue }

                        if eventsPresent.isEmpty {
                            AppEmptyState(
                                systemImage: "link.badge.plus",
                                title: Text("No hooks registered in \(group.title).", bundle: .module)
                            )
                            .padding(.vertical, 40)
                        } else {
                            ForEach(eventsPresent) { event in
                                eventSection(event: event, hooks: group.hooks.filter { $0.event == event })
                            }
                        }
                    }
                    .padding(24)
                }
            } else {
                VStack(spacing: 12) {
                    Text("Source group not found.", bundle: .module)
                        .foregroundStyle(.appSecondary)
                    Button { dismiss() } label: { Text("Close", bundle: .module) }
                        .appAction(.secondary)
                }
                .padding(40)
            }
        }
        .frame(minWidth: 620, minHeight: 520)
        .sheet(item: $editingHook) { hook in
            HookEditorSheet(
                existingHook: hook,
                onSave: { updated in
                    if updated.sourceType == .custom {
                        hookStore.updateCustomHook(updated)
                    }
                    editingHook = nil
                },
                onDismiss: {
                    editingHook = nil
                }
            )
        }
        .sheet(isPresented: $showingOptionsSheet) {
            if let group = currentGroup {
                HookOptionsConfigSheet(group: group)
            }
        }
        .confirmationDialog(
            Text("Delete Hook", bundle: .module),
            isPresented: Binding(
                get: { hookPendingDeletion != nil },
                set: { if !$0 { hookPendingDeletion = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button(role: .destructive) {
                if let h = hookPendingDeletion {
                    hookStore.deleteCustomHook(id: h.id)
                    hookPendingDeletion = nil
                }
            } label: {
                Text("Delete", bundle: .module)
            }
            Button(role: .cancel) {
                hookPendingDeletion = nil
            } label: {
                Text("Cancel", bundle: .module)
            }
        } message: {
            Text("Are you sure you want to delete this custom hook? This action cannot be undone.", bundle: .module)
        }
    }

    // MARK: - Review Warning Banner

    private func reviewBanner(group: AppHookSourceGroup) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: "exclamationmark.circle.fill")
                .foregroundStyle(AppAttention.color)
                .themedFont(.title3)
                .padding(.top, 2)

            VStack(alignment: .leading, spacing: 4) {
                Text("Hooks can run outside of the sandbox so we ask you to review any recently installed or modified hooks", bundle: .module)
                    .themedFont(.small, weight: .medium)
                    .foregroundStyle(.appText)

                if group.unreviewedCount > 0 {
                    HStack(spacing: 12) {
                        Text("Pending trust review: \(group.unreviewedCount)", bundle: .module)
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)

                        Button {
                            hookStore.trustAllInGroup(group.id)
                        } label: {
                            Label { Text("Trust All in Group", bundle: .module) } icon: { Image(systemName: "checkmark.shield.fill") }
                        }
                        .appAction(.primary, size: .small)
                    }
                    .padding(.top, 4)
                }
            }

            Spacer()
        }
        .padding(14)
        .background(AppAttention.color.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                .stroke(AppAttention.color, lineWidth: 1)
        )
    }

    // MARK: - Event Section

    private func eventSection(event: AppHookEvent, hooks: [AppHookCommand]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: event.systemImage)
                    .themedFont(.callout, weight: .semibold)
                    .foregroundStyle(.appSecondary)

                VStack(alignment: .leading, spacing: 1) {
                    Text(event.displayName)
                        .themedFont(.base, weight: .semibold)
                        .accessibilityAddTraits(.isHeader)
                    Text(event.eventDescription)
                        .themedFont(.small)
                        .foregroundStyle(.appSecondary)
                }

                Spacer()

                let unreviewedInEvent = hooks.filter { !hookStore.isHookTrusted($0) }.count
                if unreviewedInEvent > 0 {
                    HStack(spacing: 4) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .themedFont(.tiny)
                            .foregroundStyle(AppAttention.color)
                        Text("Needs review: \(unreviewedInEvent)", bundle: .module)
                            .themedFont(.tiny, weight: .medium)
                            .foregroundStyle(AppAttention.color)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(AppAttention.color.opacity(0.15))
                    .clipShape(Capsule())
                }
            }

            VStack(spacing: 1) {
                ForEach(hooks) { hook in
                    hookRow(hook: hook)
                }
            }
            .background(.appSurface)
            .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                    .stroke(.appBorder, lineWidth: 1)
            )
        }
    }

    // MARK: - Hook Row & Expandable Card

    private func hookRow(hook: AppHookCommand) -> some View {
        let isExpanded = expandedHookIDs.contains(hook.id)
        let isTrusted = hookStore.isHookTrusted(hook)

        return VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 12) {
                // Hook Name / Title
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(hook.name)
                            .themedFont(.small, weight: .medium)

                        if let matcher = hook.matcher, !matcher.isEmpty {
                            Text("for \(matcher)", bundle: .module)
                                .themedCode(.tiny)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.appAccent.opacity(0.15))
                                .clipShape(RoundedRectangle(cornerRadius: 4))
                        }

                        if hook.isAsync {
                            Text("async", bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1)
                                .background(.appBorder)
                                .clipShape(RoundedRectangle(cornerRadius: 3))
                        }

                        // Prompt/agent hooks load but are never evaluated
                        // (see AppHookExecutionEngine); the badge keeps the
                        // no-op from being a silent one.
                        if hook.type == .prompt {
                            Text("not evaluated", bundle: .module)
                                .themedFont(.tiny, weight: .medium)
                                .foregroundStyle(AppAttention.color)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(AppAttention.color.opacity(0.12))
                                .clipShape(Capsule())
                                .help(Text("Prompt-type hooks are not run by this client. The entry is shown so the gap is visible.", bundle: .module))
                        }
                    }
                }

                Spacer()

                // Source reveal link
                if let sourcePath = hook.sourcePath {
                    Button {
                        NSWorkspace.shared.selectFile(sourcePath, inFileViewerRootedAtPath: "")
                    } label: {
                        Image(systemName: "arrow.up.right.square")
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)
                    }
                    .buttonStyle(.plain)
                    .help(Text("Reveal source file: \(sourcePath)", bundle: .module))
                    .accessibilityLabel(Text("Reveal in Finder", bundle: .module))
                }

                // Expand/Collapse Chevron
                Button {
                    TSMotion.animate(TSMotion.select) {
                        if isExpanded {
                            expandedHookIDs.remove(hook.id)
                        } else {
                            expandedHookIDs.insert(hook.id)
                        }
                    }
                } label: {
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .themedFont(.small, weight: .semibold)
                        .foregroundStyle(.appSecondary)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(isExpanded
                    ? Text("Hide details for \(hook.name)", bundle: .module)
                    : Text("Show details for \(hook.name)", bundle: .module))

                // Trust Button (if unreviewed)
                if !isTrusted {
                    Button {
                        hookStore.trustHook(hook)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "checkmark.shield")
                            Text("Trust", bundle: .module)
                        }
                    }
                    .appAction(.primary, size: .small)
                }

                // Named by the hook: an empty label left VoiceOver
                // announcing an unnamed switch in every row.
                Toggle(isOn: Binding(
                    get: { hook.isEnabled },
                    set: { _ in hookStore.toggleHookEnabled(id: hook.id) }
                )) {
                    Text(hook.name)
                }
                .toggleStyle(.switch)
                .labelsHidden()
                .controlSize(.small)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            // Expanded detail view
            if isExpanded {
                Divider()
                VStack(alignment: .leading, spacing: 10) {
                    // Command box
                    VStack(alignment: .leading, spacing: 4) {
                        Group {
                            switch hook.type {
                            case .command: Text("Command Script", bundle: .module)
                            case .http: Text("Webhook URL", bundle: .module)
                            case .prompt: Text("Prompt", bundle: .module)
                            }
                        }
                            .themedFont(.tiny, weight: .semibold)
                            .foregroundStyle(.appSecondary)

                        Text(hook.command)
                            .themedCode(.small)
                            .textSelection(.enabled)
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.appElevated)
                            .clipShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
                    }

                    // Metadata row
                    HStack(spacing: 16) {
                        if let ifCond = hook.ifCondition, !ifCond.isEmpty {
                            Label { Text("If: \(ifCond)", bundle: .module) } icon: { Image(systemName: "line.3.horizontal.decrease.circle") }
                                .themedFont(.small)
                                .foregroundStyle(.appSecondary)
                        }

                        Label { Text("Shell: \(hook.shell.rawValue)", bundle: .module) } icon: { Image(systemName: "terminal") }
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)

                        Label { Text("Timeout: \(Int(hook.timeoutSeconds))s", bundle: .module) } icon: { Image(systemName: "clock") }
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)

                        Spacer()

                        if hook.sourceType == .custom {
                            Button {
                                editingHook = hook
                            } label: { Text("Edit...", bundle: .module) }
                            .appAction(.secondary, size: .small)

                            Button(role: .destructive) {
                                hookPendingDeletion = hook
                            } label: { Text("Delete", bundle: .module) }
                            .appAction(.destructive, size: .small)
                        }
                    }
                }
                .padding(14)
                .background(.appSurface)
            }
        }
    }
}
