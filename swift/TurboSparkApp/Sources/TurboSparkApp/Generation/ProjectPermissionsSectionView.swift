import AppKit
import SwiftUI

/// Option for project-level Forge Tool-Call Guardrails override.
enum AppProjectGuardrailsOption: String, CaseIterable, Identifiable {
    case auto = "auto"
    case enabled = "enabled"
    case disabled = "disabled"

    var id: String { rawValue }

    var asOptionalBool: Bool? {
        switch self {
        case .auto: return nil
        case .enabled: return true
        case .disabled: return false
        }
    }

    static func from(optionalBool: Bool?) -> AppProjectGuardrailsOption {
        guard let b = optionalBool else { return .auto }
        return b ? .enabled : .disabled
    }
}

/// Settings section for project tool execution permissions, presets, and guardrails policy.
struct ProjectPermissionsSectionView: View {
    @Binding var permissionMode: AppPermissionMode
    @Binding var fileReadPermission: AppToolPermission
    @Binding var fileWritePermission: AppToolPermission
    @Binding var terminalPermission: AppToolPermission
    @Binding var webPermission: AppToolPermission
    @Binding var mcpPermission: AppToolPermission
    @Binding var automationPermission: AppToolPermission
    @Binding var browserPermission: AppToolPermission
    @Binding var browserOriginAllowlist: [String]
    @Binding var computerUsePermission: AppToolPermission
    @Binding var guardrailsOption: AppProjectGuardrailsOption
    @Binding var formatterMode: ProjectFormatterMode
    @Binding var lspMode: ProjectLSPMode
    /// The app-wide formatter switch, read live so the note below follows a
    /// change made in Settings while this sheet is open.
    @AppStorage(FormatterSettings.enabledKey) private var formatterAppWideEnabled = false
    /// The app-wide language server switch, read live like the one above.
    @AppStorage(LSPSettings.enabledKey) private var lspAppWideEnabled = false
    @StateObject private var browserPermissionModel: BrowserProjectPermissionsSettingsViewModel

    init(
        permissionMode: Binding<AppPermissionMode>,
        fileReadPermission: Binding<AppToolPermission>,
        fileWritePermission: Binding<AppToolPermission>,
        terminalPermission: Binding<AppToolPermission>,
        webPermission: Binding<AppToolPermission>,
        mcpPermission: Binding<AppToolPermission>,
        automationPermission: Binding<AppToolPermission>,
        browserPermission: Binding<AppToolPermission>,
        browserOriginAllowlist: Binding<[String]>,
        computerUsePermission: Binding<AppToolPermission>,
        guardrailsOption: Binding<AppProjectGuardrailsOption>,
        formatterMode: Binding<ProjectFormatterMode>,
        lspMode: Binding<ProjectLSPMode>
    ) {
        _permissionMode = permissionMode
        _fileReadPermission = fileReadPermission
        _fileWritePermission = fileWritePermission
        _terminalPermission = terminalPermission
        _webPermission = webPermission
        _mcpPermission = mcpPermission
        _automationPermission = automationPermission
        _browserPermission = browserPermission
        _browserOriginAllowlist = browserOriginAllowlist
        _computerUsePermission = computerUsePermission
        _guardrailsOption = guardrailsOption
        _formatterMode = formatterMode
        _lspMode = lspMode
        _browserPermissionModel = StateObject(wrappedValue: BrowserProjectPermissionsSettingsViewModel(
            permission: browserPermission.wrappedValue,
            originAllowlist: browserOriginAllowlist.wrappedValue
        ) { updatedPermission, updatedOrigins in
            browserPermission.wrappedValue = updatedPermission
            browserOriginAllowlist.wrappedValue = updatedOrigins
        })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppAdaptiveHeader {
                Text("Tool Permissions & Risk Policy", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
            } actions: {
                Menu {
                    Button { applyPreset(.auto) } label: { Text("Auto (Recommended)", bundle: .module) }
                    Button { applyPreset(.alwaysAsk) } label: { Text("Always Ask", bundle: .module) }
                    Button { applyPreset(.permissive) } label: { Text("Permissive (Allow All)", bundle: .module) }
                    Button { applyPreset(.readOnly) } label: { Text("Read Only", bundle: .module) }
                } label: {
                    Text("Presets", bundle: .module)
                }
                .menuStyle(.borderlessButton)
                .themedFont(.small)
                .accessibilityLabel(Text("Permission presets", bundle: .module))
                .accessibilityHint(Text("Applies a recommended set of tool permissions", bundle: .module))
            }

            // Mode Selector
            VStack(alignment: .leading, spacing: 6) {
                Text("Execution Mode", bundle: .module)
                    .themedFont(.small, weight: .medium)
                    .foregroundStyle(.appSecondary)
                    .accessibilityAddTraits(.isHeader)

                // Picking a mode applies its preset, as the composer's mode
                // menu does. A binding setter rather than `onChange`, so the
                // Presets menu (whose `.auto` differs from `preset(for: .auto)`)
                // is not overwritten when it sets the mode itself.
                AppPicker(selection: Binding(
                    get: { permissionMode },
                    set: { applyPreset(AppProjectPermissions.preset(for: $0)) }
                )) {
                    ForEach(AppPermissionMode.allCases) { mode in
                        // Every short label is a catalog key.
                        Label {
                            Text(LocalizedStringKey(mode.shortLabel), bundle: .module)
                        } icon: {
                            Image(systemName: mode.systemImage)
                        }
                        .tag(mode)
                    }
                } label: { Text("Execution Mode", bundle: .module) }
                .pickerStyle(.menu)
                .accessibilityLabel(Text("Permission execution mode", bundle: .module))

                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: permissionMode.systemImage)
                        .foregroundStyle(.appAccent)
                        .themedFont(.small)
                    permissionMode.approvalDescriptionText
                        .themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.appElevated, in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            }

            // Granular Category Overrides
            VStack(spacing: 8) {
                permissionRow(title: "File Reading", desc: "List directories and inspect code files", selection: $fileReadPermission)
                permissionRow(title: "File Writing", desc: "Create, edit, or modify files", selection: $fileWritePermission)
                permissionRow(title: "Terminal Commands", desc: "Execute shell commands in project root", selection: $terminalPermission)
                permissionRow(title: "Web Requests", desc: "Fetch web documentation and search", selection: $webPermission)
                permissionRow(title: "MCP External Tools", desc: "Invoke external MCP server tools", selection: $mcpPermission)
                permissionRow(title: "Automation & Crons", desc: "Schedule background tasks and monitors", selection: $automationPermission)
                permissionRow(title: "Computer Use", desc: "Click and type in Mac apps you allow", selection: $computerUsePermission)
                categoryModeNote
            }
            .padding(12)
            .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))

            browserPermissionsSection

            // Forge Guardrails project option
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Forge Tool-Call Guardrails", bundle: .module)
                        .themedFont(.base, weight: .medium)
                    Text("Repair malformed dialect calls and validate schemas", bundle: .module)
                        .themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                }
                Spacer()
                AppPicker(selection: $guardrailsOption) {
                    Text("Auto (Model Default)", bundle: .module).tag(AppProjectGuardrailsOption.auto)
                    Text("Always Enabled", bundle: .module).tag(AppProjectGuardrailsOption.enabled)
                    Text("Always Disabled", bundle: .module).tag(AppProjectGuardrailsOption.disabled)
                } label: {
                    Text("Forge Guardrails project preference", bundle: .module)
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(minWidth: 140, idealWidth: 175)
            }
            .padding(12)
            .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))

            formatterRow
            lspRow
        }
    }

    /// The per-project language server toggle (OC-10). On follows the app-wide
    /// Language servers switch; off starts none for this project and stops the
    /// ones already running. It can only narrow the app-wide switch.
    private var lspRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            Toggle(isOn: Binding(
                get: { lspMode == .inherit },
                set: { lspMode = $0 ? .inherit : .off }
            )) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Allow language servers in this project", bundle: .module)
                        .themedFont(.base, weight: .medium)
                    Text("Needs the Language servers switch in Settings. Turn this off to never start a language server for this project.", bundle: .module)
                        .themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if !lspAppWideEnabled {
                Text("Language servers are off in Settings, so none run in any project.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(12)
        .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
    }

    /// The per-project formatter toggle (OC-11). On follows the app-wide
    /// Formatters switch; off keeps every formatter away from this project.
    /// It can only narrow the app-wide switch, so with that switch off the
    /// toggle has nothing to grant and the note says why.
    private var formatterRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            Toggle(isOn: Binding(
                get: { formatterMode == .inherit },
                set: { formatterMode = $0 ? .inherit : .off }
            )) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Allow formatters in this project", bundle: .module)
                        .themedFont(.base, weight: .medium)
                    Text("Needs the Formatters switch in Settings. Turn this off to never run a formatter on this project's files.", bundle: .module)
                        .themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if !formatterAppWideEnabled {
                Text("Formatters are off in Settings, so none run in any project.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(12)
        .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
    }

    /// What the engine ignores in the selected mode, so a row's value is
    /// never read as a promise the mode does not keep.
    @ViewBuilder private var categoryModeNote: some View {
        switch permissionMode {
        case .readOnly:
            Text("Read Only allows file reading only. The other rows are not used in this mode.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        case .permissive, .fullAccess:
            Text("In this mode a row set to Ask Before Execution runs without prompting. Deny still refuses.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        case .ask, .auto, .agentAuto:
            EmptyView()
        }
    }

    private var browserPermissionsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Browser access", bundle: .module)
                .themedFont(.base, weight: .medium)
                .accessibilityAddTraits(.isHeader)

            AppPicker(
                selection: Binding(
                    get: { browserPermissionModel.permission },
                    set: { browserPermissionModel.setPermission($0) }
                )
            ) {
                ForEach(AppToolPermission.allCases) { permission in
                    Text(LocalizedStringKey(permission.label), bundle: .module).tag(permission)
                }
            } label: {
                Text("Browser access", bundle: .module)
            }
            .pickerStyle(.menu)
            .accessibilityLabel(Text("Browser access", bundle: .module))

            Text("Site grants match exact HTTP(S) origins and are limited to 256 per project. Actions ask by default.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)
            Text("Always Allow and Ask Before Execution behave the same here: the agent acts on a site only after its exact origin is granted.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)

            Text("Allowed site origins", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .accessibilityAddTraits(.isHeader)

            if !browserPermissionModel.originAllowlist.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(browserPermissionModel.originAllowlist, id: \.self) { origin in
                        HStack(spacing: 8) {
                            Text(origin)
                                .themedFont(.tiny, systemDesign: .monospaced)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 4)
                            Button {
                                browserPermissionModel.revokeOrigin(origin)
                            } label: {
                                Label {
                                    Text("Remove", bundle: .module)
                                } icon: {
                                    Image(systemName: "minus.circle")
                                }
                            }
                            .appAction(.quiet, size: .small)
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                // The prompt is an example origin, not prose.
                TextField(
                    text: $browserPermissionModel.originDraft,
                    prompt: Text(verbatim: "https://example.com")
                ) {
                    Text("Exact HTTP(S) origin", bundle: .module)
                }
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("Exact HTTP(S) origin", bundle: .module))
                Button {
                    browserPermissionModel.addOrigin()
                } label: {
                    Text("Add", bundle: .module)
                }
                .appAction(.secondary)
            }

            if let feedback = browserPermissionModel.feedback {
                Text(LocalizedStringKey(feedback.localizationKey), bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(AppAttention.color)
                    .accessibilityAddTraits(.updatesFrequently)
            }
        }
        .padding(12)
        .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
    }

    /// `title` and `desc` are catalog keys; the picker carries `title` as
    /// its accessible name, so VoiceOver says which category it sets.
    private func permissionRow(
        title: LocalizedStringKey, desc: LocalizedStringKey, selection: Binding<AppToolPermission>
    ) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(title, bundle: .module)
                    .themedFont(.base, weight: .medium)
                Text(desc, bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }
            Spacer()
            AppPicker(selection: selection) {
                ForEach(AppToolPermission.allCases) { perm in
                    Text(LocalizedStringKey(perm.label), bundle: .module).tag(perm)
                }
            } label: {
                Text(title, bundle: .module)
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(minWidth: 140, idealWidth: 175)
        }
    }

    private func applyPreset(_ permissions: AppProjectPermissions) {
        permissionMode = permissions.mode
        fileReadPermission = permissions.fileRead
        fileWritePermission = permissions.fileWrite
        terminalPermission = permissions.terminal
        webPermission = permissions.web
        mcpPermission = permissions.mcp
        automationPermission = permissions.automation
        // Through the model, which owns the browser binding and its picker.
        browserPermissionModel.setPermission(permissions.browser)
        computerUsePermission = permissions.computerUse
    }
}
