import SwiftUI

/// Modal sheet for creating a new agent or editing an existing user- or
/// project-scoped agent definition. Built-ins and plugin agents are not
/// editable here (they are code and plugin-owned files respectively), which
/// the pane enforces by not offering the button; the save path refuses them
/// again, so a stale sheet cannot write either.
/// Gotcha 45: A view type whose helpers call each other needs an explicit
/// @MainActor on the type.
@MainActor
public struct AgentEditorSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss

    var agentToEdit: AppAgentDefinition?

    @FocusState private var isNameFocused: Bool

    @State private var name: String = ""
    @State private var displayNameText: String = ""
    @State private var descriptionText: String = ""
    @State private var allowedToolsText: String = ""
    @State private var disallowedToolsText: String = ""
    @State private var maxTurns: Int = 5
    @State private var isProjectScope: Bool = false
    @State private var systemPrompt: String = ""

    public init(model: AppModel, agentToEdit: AppAgentDefinition? = nil) {
        self.model = model
        self.agentToEdit = agentToEdit
    }

    /// The scope a SAVE would write into. Fixed while editing: the file's
    /// location is part of its identity, and moving scopes is a delete plus
    /// a create, not an edit.
    private var effectiveScope: AppAgentScope {
        if agentToEdit != nil { return agentToEdit?.scope ?? .userGlobal }
        return isProjectScope ? .project : .userGlobal
    }

    public var body: some View {
        VStack(spacing: 0) {
            HStack {
                Group {
                    if agentToEdit == nil {
                        Text("Create New Agent", bundle: .module)
                    } else {
                        Text("Edit Agent: \(name)", bundle: .module)
                    }
                }
                .themedFont(.base, weight: .semibold)
                Spacer()
                Button {
                    dismiss()
                } label: {
                    Text("Cancel", bundle: .module)
                }
                .appAction(.secondary)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .background(.appPage)

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    HStack(spacing: 16) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Agent Name", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            TextField(text: $name, prompt: Text(verbatim: "deploy-auditor, doc-writer")) {
                                Text("Agent Name", bundle: .module)
                            }
                            .focused($isNameFocused)
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                                .disabled(agentToEdit != nil)
                            Text("The name the `agent` tool and /slash commands resolve. Fixed once created.",
                                 bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Scope", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            AppSegmentedPicker(selection: $isProjectScope, label: Text("Scope", bundle: .module), overflow: .stacked) {
                                [
                                    AppSegment(AppStrings.localized("User Scope (~/.turbospark/agents)"), value: false),
                                    AppSegment(AppStrings.localized("Project Scope (.turbospark/agents)"), value: true),
                                ]
                            }
                            .labelsHidden()
                            .disabled(agentToEdit != nil || model.selectedProject == nil)
                            if isProjectScope && model.selectedProject == nil && agentToEdit == nil {
                                Text("Open a project to write a project-scoped agent.", bundle: .module)
                                    .themedFont(.tiny)
                                    .foregroundStyle(.appSecondary)
                            }
                        }
                    }

                    HStack(spacing: 16) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Display Name", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            TextField(text: $displayNameText, prompt: Text("e.g. Deploy Auditor", bundle: .module)) {
                                Text("Display Name", bundle: .module)
                            }
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Stepper(value: $maxTurns, in: 1...AppAgentDefinition.maxTurnsCeiling) {
                                Text("Max Turns: \(maxTurns)", bundle: .module)
                                    .themedFont(.small)
                            }
                            .accessibilityValue(Text(verbatim: "\(maxTurns)"))
                            Text("Upper bound on the agent's autonomous turns (1 to \(AppAgentDefinition.maxTurnsCeiling)).",
                                 bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Description (when to use)", bundle: .module)
                            .themedFont(.small, weight: .semibold)
                        TextField(text: $descriptionText, prompt: Text("Shown to the model in the agent listing and in Settings; state when this agent should be picked...", bundle: .module)) {
                            Text("Description (when to use)", bundle: .module)
                        }
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                    }

                    HStack(spacing: 16) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Allowed Tools (Comma-separated)", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            TextField(text: $allowedToolsText, prompt: Text(verbatim: "FileRead, Grep, Bash")) {
                                Text("Allowed Tools (Comma-separated)", bundle: .module)
                            }
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            Text("Leave empty for the default tool set.", bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Disallowed Tools (Comma-separated)", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            TextField(text: $disallowedToolsText, prompt: Text(verbatim: "FileWrite, FileEdit, agent")) {
                                Text("Disallowed Tools (Comma-separated)", bundle: .module)
                            }
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            Text("Refused even if the allowlist would permit them.", bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("System Prompt", bundle: .module)
                            .themedFont(.small, weight: .semibold)
                        TextEditor(text: $systemPrompt)
                            .themedCode(.base)
                            .appEditorSurface(minHeight: 180)
                            .accessibilityLabel(Text("System Prompt", bundle: .module))
                    }
                }
                .padding(20)
            }

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            HStack {
                Spacer()
                Button {
                    saveAction()
                } label: {
                    if agentToEdit == nil {
                        Text("Create Agent", bundle: .module)
                    } else {
                        Text("Save", bundle: .module)
                    }
                }
                .appAction(.primary)
                .disabled(!canSave)
                .help(!canSave
                    ? Text("An agent name and system instructions are required to save.", bundle: .module)
                    : (agentToEdit == nil ? Text("Create Agent", bundle: .module) : Text("Save", bundle: .module)))
                .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .background(.appPage)
        }
        .frame(minWidth: 620, minHeight: 520)
        .onAppear {
            loadEditingAgent()
            if agentToEdit == nil {
                isNameFocused = true
            }
        }
    }

    private var canSave: Bool {
        !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func loadEditingAgent() {
        guard let agent = agentToEdit else { return }
        name = agent.name
        displayNameText = agent.displayName
        descriptionText = agent.agentDescription
        allowedToolsText = (agent.tools ?? []).joined(separator: ", ")
        disallowedToolsText = (agent.disallowedTools ?? []).joined(separator: ", ")
        maxTurns = agent.maxTurns
        isProjectScope = agent.scope == .project
        systemPrompt = agent.systemPrompt
    }

    private func parseToolList(_ text: String) -> [String]? {
        let items = text
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return items.isEmpty ? nil : items
    }

    private func saveAction() {
        if let resolved = agentToEdit {
            // Edit the on-disk definition, not the resolved one: the resolved
            // view carries a built-in's tool ceiling for a shadowing project
            // agent and would write it into the user's file. Tool lists are
            // only taken from the form when the user actually changed them.
            var agent = resolved
            if let path = resolved.filePath,
                let onDisk = try? AgentParser.parseFile(
                    at: URL(fileURLWithPath: path), scope: resolved.scope,
                    sourceAgent: resolved.sourceAgent)
            {
                agent = onDisk
            }
            let toolsChanged = parseToolList(allowedToolsText) != resolved.tools
            let disallowedChanged = parseToolList(disallowedToolsText) != resolved.disallowedTools
            agent.displayName = displayNameText.isEmpty ? agent.name.capitalized : displayNameText
            agent.agentDescription = descriptionText
            if toolsChanged { agent.tools = parseToolList(allowedToolsText) }
            if disallowedChanged { agent.disallowedTools = parseToolList(disallowedToolsText) }
            agent.maxTurns = maxTurns
            agent.systemPrompt = systemPrompt
            model.updateAgent(agent)
        } else {
            model.createAgent(
                name: name,
                displayName: displayNameText.isEmpty ? nil : displayNameText,
                description: descriptionText,
                systemPrompt: systemPrompt,
                tools: parseToolList(allowedToolsText),
                disallowedTools: parseToolList(disallowedToolsText),
                maxTurns: maxTurns,
                scope: effectiveScope)
        }
        dismiss()
    }
}
