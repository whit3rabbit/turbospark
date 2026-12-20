import SwiftUI

/// Modal sheet for creating a new skill or editing an existing skill definition.
@MainActor
public struct SkillEditorSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss

    var skillToEdit: AppSkill?
    var defaultScope: SkillScope
    private let capturedProjectPath: String?

    @FocusState private var isNameFocused: Bool

    @State private var name: String = ""
    @State private var descriptionText: String = ""
    @State private var allowedToolsText: String = ""
    @State private var pathsText: String = ""
    @State private var content: String = ""
    @State private var isProjectScope: Bool = false
    @State private var context: SkillExecutionContext = .inline
    @State private var shell: SkillShellType = .bash

    public init(model: AppModel, skillToEdit: AppSkill? = nil, defaultScope: SkillScope = .userGlobal) {
        self.model = model
        self.skillToEdit = skillToEdit
        self.defaultScope = defaultScope
        self.capturedProjectPath = defaultScope.projectRootURL?.path ?? model.selectedProject?.rootDirectoryPath
    }

    public var body: some View {
        VStack(spacing: 0) {
            // Header
            AppAdaptiveHeader {
                Group {
                    if skillToEdit == nil {
                        Text("Create New Skill", bundle: .module)
                    } else {
                        Text("Edit Skill: \(name)", bundle: .module)
                    }
                }
                .themedFont(.base, weight: .semibold)
            } actions: {
                Button {
                    dismiss()
                } label: { Text("Cancel", bundle: .module) }
                .appAction(.secondary)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .background(.appPage)

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            // Form Content
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // Name & Scope
                    HStack(spacing: 16) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Skill Name", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            TextField(text: $name, prompt: Text(verbatim: "git-workflow, jupyter-skill")) {
                                Text("Skill Name", bundle: .module)
                            }
                            .focused($isNameFocused)
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Scope", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            AppSegmentedPicker(selection: $isProjectScope, label: Text("Scope", bundle: .module), overflow: .stacked) {
                                [
                                    AppSegment(AppStrings.localized("User Scope (~/.turbospark/skills)"), value: false),
                                    AppSegment(AppStrings.localized("Project Scope (.turbospark/skills)"), value: true),
                                ]
                            }
                            .labelsHidden()
                            .disabled(capturedProjectPath == nil && !isProjectScope)
                            if capturedProjectPath == nil && !isProjectScope {
                                Text("Project scope requires an open project.", bundle: .module)
                                    .themedFont(.tiny)
                                    .foregroundStyle(.appSecondary)
                            }
                        }
                    }

                    // Description
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Description", bundle: .module)
                            .themedFont(.small, weight: .semibold)
                        TextField(text: $descriptionText, prompt: Text("Brief summary of what this skill does and when to activate it...", bundle: .module)) {
                            Text("Description", bundle: .module)
                        }
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                    }

                    // Allowed Tools
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Allowed Tools (Comma-separated)", bundle: .module)
                            .themedFont(.small, weight: .semibold)
                        TextField(text: $allowedToolsText, prompt: Text(verbatim: "Bash(git:*), Read, write_file, search_code")) {
                            Text("Allowed Tools (Comma-separated)", bundle: .module)
                        }
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        Text("Tool permissions allowed during execution of this skill.", bundle: .module)
                            .themedFont(.tiny)
                            .foregroundStyle(.appSecondary)
                    }

                    // Path Triggers
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Activation Path Triggers (Comma-separated)", bundle: .module)
                            .themedFont(.small, weight: .semibold)
                        TextField(text: $pathsText, prompt: Text(verbatim: "*.ipynb, src/**/*.ts, Cargo.toml")) {
                            Text("Activation Path Triggers (Comma-separated)", bundle: .module)
                        }
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        Text("Glob patterns that will trigger activation when editing matching files.", bundle: .module)
                            .themedFont(.tiny)
                            .foregroundStyle(.appSecondary)
                    }

                    // Markdown Content
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Instruction Body (Markdown)", bundle: .module)
                                .themedFont(.small, weight: .semibold)
                            Spacer()
                            Text("Supports ${arg_name}, ${SKILL_DIR}, and ${SESSION_ID}", bundle: .module)
                                .themedFont(.tiny)
                                .foregroundStyle(.appSecondary)
                        }

                        TextEditor(text: $content)
                            .themedCode(.base)
                            .appEditorSurface(minHeight: 200)
                            .accessibilityLabel(Text("Instruction Body (Markdown)", bundle: .module))
                    }
                }
                .padding(20)
            }

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            // Footer
            HStack {
                Spacer()
                Button {
                    saveAction()
                } label: { Text("Save Skill", bundle: .module) }
                .appAction(.primary)
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? Text("A skill name is required to save.", bundle: .module)
                    : Text("Save Skill", bundle: .module))
                .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .background(.appPage)
        }
        .frame(minWidth: 560, minHeight: 480)
        .onAppear {
            if let skill = skillToEdit {
                name = skill.name
                descriptionText = skill.manifest.description ?? ""
                allowedToolsText = skill.manifest.allowedTools.joined(separator: ", ")
                pathsText = skill.manifest.paths.joined(separator: ", ")
                content = skill.content
                isProjectScope = skill.scope.isProjectScope
                context = skill.manifest.context
                shell = skill.manifest.shell
            } else {
                isProjectScope = defaultScope.isProjectScope
                content = AppStrings.localized("# Workflow Instructions\n\n1. Analyze the context...\n2. Execute necessary steps...")
                isNameFocused = true
            }
        }
    }

    private func saveAction() {
        let toolsList = allowedToolsText
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        let pathsList = pathsText
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        let targetScope: SkillScope
        if isProjectScope, let path = capturedProjectPath {
            targetScope = .projectLocal(projectPath: path)
        } else {
            targetScope = .userGlobal
        }

        if var skill = skillToEdit {
            skill.manifest.name = name
            skill.manifest.description = descriptionText.isEmpty ? nil : descriptionText
            skill.manifest.allowedTools = toolsList
            skill.manifest.paths = pathsList
            skill.manifest.context = context
            skill.manifest.shell = shell
            skill.content = content
            model.updateSkill(skill)
        } else {
            model.createNewSkill(
                name: name,
                description: descriptionText,
                content: content,
                allowedTools: toolsList,
                paths: pathsList,
                scope: targetScope
            )
        }

        dismiss()
    }
}
