import AppKit
import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Modal sheet for adding or editing an MCP server configuration.
@MainActor
public struct McpServerEditorSheet: View {
    let existingConfig: McpServerConfig?
    let workingDirectory: URL?
    /// Names already taken at the scope this server is being saved into,
    /// with the server BEING EDITED excluded by the caller so it can keep its
    /// own name.
    ///
    /// A server's NAME is its identity: `AppToolRegistry.executeMcpCall` picks
    /// with `first(where:)` and `AppToolPermissionEngine.evaluate` resolves its
    /// auto-approve arm the same way, so two servers sharing one name means the
    /// second is unreachable and the approval card cannot tell them apart.
    let existingNames: [String]
    let onSave: (McpServerConfig) -> Void
    let onDismiss: () -> Void

    @Environment(\.appTheme) private var theme
    @FocusState private var isNameFocused: Bool

    @State private var name: String = ""
    @State private var transportType: String = "stdio"
    @State private var command: String = "npx"
    @State private var argsText: String = ""
    @State private var envText: String = ""
    @State private var cwdText: String = ""
    @State private var envPassthroughText: String = ""
    @State private var urlText: String = ""
    @State private var headersText: String = ""
    @State private var isEnabled: Bool = true
    @State private var autoApprove: Bool = false
    @State private var serverDescription: String = ""
    @State private var discoveredTools: [McpDiscoveredTool] = []

    @State private var isTesting: Bool = false
    @State private var testResult: String?
    @State private var testIsError: Bool = false

    public init(
        existingConfig: McpServerConfig? = nil,
        workingDirectory: URL? = nil,
        existingNames: [String] = [],
        onSave: @escaping (McpServerConfig) -> Void,
        onDismiss: @escaping () -> Void
    ) {
        self.existingConfig = existingConfig
        self.workingDirectory = workingDirectory
        self.existingNames = existingNames
        self.onSave = onSave
        self.onDismiss = onDismiss
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    basicSection
                    transportSection
                    if transportType == "stdio" {
                        stdioDetailsSection
                    } else {
                        sseDetailsSection
                    }
                    permissionsSection
                    testConnectionSection
                }
                .padding(20)
            }
            Divider()
            footer
        }
        .frame(minWidth: 540, minHeight: 640)
        .onAppear {
            populateValues()
            if existingConfig == nil {
                isNameFocused = true
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                // Same words as the pane's button and the server menu.
                Group {
                    if existingConfig == nil {
                        Text("Add Server", bundle: .module)
                    } else {
                        Text("Edit Server", bundle: .module)
                    }
                }
                .themedFont(.base, weight: .semibold)
                Text("Configure Model Context Protocol server parameters and execution transport.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }
            Spacer()
            Button { onDismiss() } label: { Text("Close", bundle: .module) }
                .appAction(.quiet)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var basicSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Server Identity", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .accessibilityAddTraits(.isHeader)

            VStack(alignment: .leading, spacing: 4) {
                Text("Server Name", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
                TextField(text: $name, prompt: Text(verbatim: "codebase-memory-mcp")) {
                    Text("Server Name", bundle: .module)
                }
                .focused($isNameFocused)
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Description (Optional)", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
                TextField(text: $serverDescription, prompt: Text("e.g. Knowledge graph and symbol search", bundle: .module)) {
                    Text("Description (Optional)", bundle: .module)
                }
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
            }
        }
    }

    private var transportSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Transport Type", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .accessibilityAddTraits(.isHeader)

            AppSegmentedPicker(selection: $transportType, label: Text("Transport", bundle: .module), overflow: .stacked) {
                [
                    AppSegment(AppStrings.localized("Local Subprocess (Stdio)"), value: "stdio"),
                    AppSegment(AppStrings.localized("Remote Endpoint (SSE)"), value: "sse"),
                ]
            }
        }
    }

    private var stdioDetailsSection: some View {
        McpStdioTransportFields(
            command: $command,
            argsText: $argsText,
            envText: $envText,
            cwdText: $cwdText,
            envPassthroughText: $envPassthroughText)
    }

    private var sseDetailsSection: some View {
        McpRemoteTransportFields(
            urlText: $urlText,
            headersText: $headersText,
            urlIsValid: parsedEndpointURL != nil)
    }

    private var permissionsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Execution Settings", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .accessibilityAddTraits(.isHeader)

            Toggle(isOn: $isEnabled) {
                Text("Enable Server", bundle: .module)
            }
            Toggle(isOn: $autoApprove) {
                Text("Auto-Approve Tools (skip interactive prompt)", bundle: .module)
            }
        }
    }

    private var testConnectionSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Connection & Discovered Tools", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                if isTesting {
                    AppProgressBar(value: nil, label: Text("Loading...", bundle: .module), size: .compact)
                        .frame(minWidth: 32, idealWidth: 48, maxWidth: 64)
                }
                Button {
                    Task { await runConnectionTest() }
                } label: {
                    Label { Text("Test Connection", bundle: .module) } icon: { Image(systemName: "bolt.fill") }
                }
                .appAction(.secondary, size: .small)
                .disabled(isTesting || validationMessage != nil)
            }

            if let testResult {
                Text(testResult)
                    .themedFont(.small)
                    .foregroundStyle(testIsError ? theme.warning : theme.accentText)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(testIsError ? theme.warning.opacity(0.12) : theme.accentTint)
                    .clipShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            }

            if !discoveredTools.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Discovered Tools (\(discoveredTools.count)):", bundle: .module)
                        .themedFont(.small, weight: .medium)
                    ForEach(discoveredTools) { tool in
                        HStack(alignment: .top, spacing: 6) {
                            Image(systemName: "wrench.fill")
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                                .padding(.top, 2)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(tool.name)
                                    .themedCode(.small, weight: .semibold)
                                Text(tool.description)
                                    .themedFont(.tiny)
                                    .foregroundStyle(.appSecondary)
                                    .lineLimit(2)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }
                .padding(8)
                .background(.appSurface)
                .clipShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            }
        }
    }

    private var footer: some View {
        HStack {
            Button { onDismiss() } label: { Text("Cancel", bundle: .module) }
                .appAction(.secondary)
                .keyboardShortcut(.cancelAction)
            if let validationMessage {
                Text(validationMessage)
                    .themedFont(.small)
                    .foregroundStyle(AppAttention.color)
                    .lineLimit(2)
            }
            Spacer()
            Button {
                saveServer()
            } label: { Text("Save Server", bundle: .module) }
            .appAction(.primary)
            .disabled(validationMessage != nil)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Validation

    /// The rules live in `McpServerFormValidation`, a pure value, so they can
    /// be tested without a window (Gotcha 26).
    private var validation: McpServerFormValidation {
        McpServerFormValidation(
            name: name,
            transport: transportType == "stdio" ? .stdio : .sse,
            command: command,
            endpointURLText: urlText,
            existingNames: existingNames)
    }

    private var parsedEndpointURL: URL? { validation.parsedEndpointURL }

    private var validationMessage: String? { validation.localizedMessage }

    private func populateValues() {
        guard let config = existingConfig else { return }
        name = config.name
        isEnabled = config.isEnabled
        autoApprove = config.autoApprove
        serverDescription = config.serverDescription ?? ""
        discoveredTools = config.discoveredTools

        switch config.transport {
        case .stdio(let cmd, let args, let env, let cwd, let passthrough):
            transportType = "stdio"
            command = cmd
            argsText = McpServerFormValidation.argsText(for: args)
            envText = env.map { "\($0.key)=\($0.value)" }.joined(separator: "\n")
            cwdText = cwd ?? ""
            envPassthroughText = passthrough.joined(separator: "\n")
        case .sse(let url, let headers):
            transportType = "sse"
            urlText = url.absoluteString
            headersText = headers.map { "\($0.key): \($0.value)" }.joined(separator: "\n")
        }
    }

    private func buildConfig() -> McpServerConfig? {
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let transport: McpTransportSpec
        if transportType == "stdio" {
            var parsedArgs = McpServerFormValidation.parseArguments(argsText)
            // Untouched text means untouched arguments: a single argument
            // with a space in it is indistinguishable from "a b" on one line.
            if case .stdio(_, let existingArgs, _, _, _)? = existingConfig?.transport,
                argsText == McpServerFormValidation.argsText(for: existingArgs)
            {
                parsedArgs = existingArgs
            }

            var envDict: [String: String] = [:]
            for line in envText.components(separatedBy: .newlines) {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard let eqIndex = trimmed.firstIndex(of: "=") else { continue }
                let k = String(trimmed[..<eqIndex]).trimmingCharacters(in: .whitespaces)
                let v = String(trimmed[trimmed.index(after: eqIndex)...]).trimmingCharacters(in: .whitespaces)
                if !k.isEmpty {
                    envDict[k] = v
                }
            }
            let trimmedCwd = cwdText.trimmingCharacters(in: .whitespacesAndNewlines)
            let passthrough = envPassthroughText.components(separatedBy: .newlines)
                .flatMap { $0.components(separatedBy: " ") }
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }

            transport = .stdio(
                command: command.trimmingCharacters(in: .whitespaces),
                args: parsedArgs,
                env: envDict,
                cwd: trimmedCwd.isEmpty ? nil : trimmedCwd,
                envPassthrough: passthrough)
        } else {
            // Refuse rather than substitute: see `parsedEndpointURL`.
            guard let cleanUrl = parsedEndpointURL else { return nil }
            var headersDict: [String: String] = [:]
            for line in headersText.components(separatedBy: .newlines) {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard let colonIndex = trimmed.firstIndex(of: ":") else { continue }
                let k = String(trimmed[..<colonIndex]).trimmingCharacters(in: .whitespaces)
                let v = String(trimmed[trimmed.index(after: colonIndex)...]).trimmingCharacters(in: .whitespaces)
                if !k.isEmpty {
                    headersDict[k] = v
                }
            }
            transport = .sse(url: cleanUrl, headers: headersDict)
        }

        return McpServerConfig(
            id: existingConfig?.id ?? UUID(),
            name: cleanName,
            transport: transport,
            isEnabled: isEnabled,
            autoApprove: autoApprove,
            sourcePath: existingConfig?.sourcePath,
            serverDescription: serverDescription.isEmpty ? nil : serverDescription,
            discoveredTools: discoveredTools,
            createdAt: existingConfig?.createdAt ?? Date(),
            updatedAt: Date()
        )
    }

    private func saveServer() {
        guard let config = buildConfig() else { return }
        onSave(config)
        onDismiss()
    }

    private func runConnectionTest() async {
        isTesting = true
        testResult = nil
        testIsError = false

        guard let config = buildConfig() else {
            testResult = validationMessage ?? AppStrings.localized("This server is not fully configured yet.")
            testIsError = true
            isTesting = false
            return
        }
        do {
            let tools = try await McpClientEngine.shared.discoverTools(for: config, workingDirectory: workingDirectory)
            discoveredTools = tools
            testResult = AppStrings.localized("Connected. Tools discovered: \(tools.count).")
            testIsError = false
        } catch {
            testResult = AppStrings.localized("Connection failed: \(error.localizedDescription)")
            testIsError = true
        }
        isTesting = false
    }
}
