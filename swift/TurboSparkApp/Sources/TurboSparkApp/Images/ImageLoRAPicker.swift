import SwiftUI
import TurboSpark
import UniformTypeIdentifiers

/// Turns imported LoRAs on and off. Shown only for a model that takes them.
@MainActor
struct ImageLoRAMenu: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var shelf = ImageLoRAShelf.shared
    @State private var managing = false

    private var entries: [ImageLoRALibrary.Entry] { shelf.entries(for: model.imageLoRAModel) }
    private var full: Bool { model.imageLoRAs.count >= AppModel.maximumImageLoRAs }

    var body: some View {
        AppMenu {
            ForEach(entries) { entry in
                let isOn = model.imageLoRAs.contains { $0.name == entry.name }
                Toggle(isOn: Binding(
                    get: { isOn },
                    set: { model.setImageLoRA(entry.name, on: $0) }
                )) { Text(verbatim: entry.name) }
                .disabled(full && !isOn)
            }
            if full {
                Text("Up to \(AppModel.maximumImageLoRAs) LoRAs can be used at once.", bundle: .module)
            }
            if !entries.isEmpty { Divider() }
            Button { managing = true } label: {
                Text("Manage LoRAs...", bundle: .module)
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "square.3.layers.3d")
                if model.imageLoRAs.isEmpty {
                    Text("LoRA", bundle: .module)
                } else {
                    Text("LoRA", bundle: .module) + Text(verbatim: " (\(model.imageLoRAs.count))")
                }
            }
        }
        .fixedSize()
        .help(Text("LoRA", bundle: .module))
        .accessibilityLabel(Text("LoRA", bundle: .module))
        .accessibilityValue(Text(verbatim: model.imageLoRAs.map(\.name).joined(separator: ", ")))
        .onAppear { shelf.reload() }
        .sheet(isPresented: $managing) { ImageLoRASheet(model: model) }
    }
}

/// One row for each LoRA in use: strength, trigger words, and remove.
@MainActor
struct ImageLoRARows: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var shelf = ImageLoRAShelf.shared

    /// The model pages suggest 0.5 to 1. Past 1.5 images fall apart.
    static let strengths: ClosedRange<Float> = 0...1.5

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach($model.imageLoRAs, id: \.name) { $lora in row($lora) }
        }
        .themedFont(.small)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func row(_ lora: Binding<ImageLoRA>) -> some View {
        let name = lora.wrappedValue.name
        let words = shelf.entries(for: model.imageLoRAModel).first { $0.name == name }?.triggerWords ?? []
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                Text(verbatim: name)
                    .lineLimit(1).truncationMode(.middle)
                    .help(Text(verbatim: name))
                    .frame(minWidth: 80, idealWidth: 200, maxWidth: 240, alignment: .leading)
                Slider(value: lora.strength, in: Self.strengths, step: 0.05) {
                    Text("Strength of \(name)", bundle: .module)
                }
                .labelsHidden()
                .frame(minWidth: 90, maxWidth: 260)
                Text(verbatim: Self.label(lora.wrappedValue.strength))
                    .monospacedDigit()
                    .foregroundStyle(.appSecondary)
                AppIconButton("xmark", label: Text("Remove \(name)", bundle: .module)) {
                    model.setImageLoRA(name, on: false)
                }
                .appAction(.quiet, size: .small)
                Spacer(minLength: 0)
            }
            // Buttons, never automatic: the words change the image.
            if !words.isEmpty {
                FlowLayout(spacing: 6, lineSpacing: 6) {
                    ForEach(Array(words.enumerated()), id: \.offset) { _, word in
                        Button { model.insertImageTrigger(word) } label: {
                            Label { Text(verbatim: word) } icon: { Image(systemName: "plus") }
                        }
                        .appAction(.quiet, size: .small)
                        .help(Text("Add \(word) to the prompt", bundle: .module))
                        .accessibilityLabel(Text("Add \(word) to the prompt", bundle: .module))
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    static func label(_ strength: Float) -> String {
        strength.formatted(.number.precision(.fractionLength(2)))
    }
}

/// Add, describe and delete LoRAs.
@MainActor
struct ImageLoRASheet: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var shelf = ImageLoRAShelf.shared
    @Environment(\.dismiss) private var dismiss
    @State private var choosing = false
    @State private var deleting: ImageLoRALibrary.Entry?

    private static var models: String {
        ImageLoRAModel.allCases.map(\.displayName)
            .formatted(.list(type: .or).locale(AppStrings.currentLanguage.locale))
    }

    private static let fileType = UTType(filenameExtension: "safetensors") ?? .data

    var body: some View {
        VStack(spacing: 0) {
            AppAdaptiveHeader {
                Text("LoRAs", bundle: .module)
                    .themedFont(.title3, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
            } actions: {
                if shelf.adding { ProgressView().controlSize(.small) }
                addButton
            }
            .padding(16)
            Divider()
            if let failure = shelf.failure {
                Label { Text(verbatim: failure).textSelection(.enabled) } icon: {
                    Image(systemName: "exclamationmark.triangle")
                }
                .themedFont(.small)
                .foregroundStyle(.appDanger)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 16).padding(.top, 12)
                .onAppear { AccessibilityNotification.Announcement(failure).post() }
            }
            if shelf.entries.isEmpty {
                AppEmptyState(
                    systemImage: "square.3.layers.3d",
                    title: Text("No LoRAs yet", bundle: .module),
                    message: Text("Add a .safetensors file made for \(Self.models). TurboSpark keeps its own copy.", bundle: .module)
                ) {}
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        ForEach(ImageLoRAModel.allCases, id: \.self) { owner in
                            let entries = shelf.entries(for: owner)
                            if !entries.isEmpty {
                                Text(verbatim: owner.displayName)
                                    .themedFont(.small, weight: .semibold)
                                    .foregroundStyle(.appSecondary)
                                    .accessibilityAddTraits(.isHeader)
                                ForEach(entries) { entry in
                                    ImageLoRANotesCard(entry: entry) { deleting = entry }
                                }
                            }
                        }
                    }
                    .padding(16)
                }
            }
            Divider()
            HStack(alignment: .top, spacing: 16) {
                Text("Each LoRA has its own license, and the image model's license applies too. A LoRA can make images more adult, whatever the prompt says.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                Button { dismiss() } label: { Text("Done", bundle: .module) }
                    .appAction(.primary)
                    .keyboardShortcut(.cancelAction)
            }
            .padding(16)
        }
        .frame(minWidth: 520, idealWidth: 620, minHeight: 400, idealHeight: 500)
        .themedFont(.base)
        .background(.appPage)
        .onAppear { shelf.failure = nil; shelf.reload() }
        .fileImporter(isPresented: $choosing, allowedContentTypes: [Self.fileType]) { result in
            if case .success(let url) = result { Task { await shelf.add(url) } }
        }
        .confirmationDialog(
            Text("Delete this LoRA?", bundle: .module),
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
            presenting: deleting
        ) { entry in
            Button(role: .destructive) {
                if shelf.delete(entry) {
                    model.imageLoRASelections[entry.model]?.removeAll { $0.name == entry.name }
                }
            } label: { Text("Delete", bundle: .module) }
            Button(role: .cancel) {} label: { Text("Cancel", bundle: .module) }
        } message: { entry in
            Text("TurboSpark's copy of \(entry.name) is deleted. The file you added is not changed.", bundle: .module)
        }
    }

    private var addButton: some View {
        Button { choosing = true } label: {
            Label { Text("Add LoRA...", bundle: .module) } icon: { Image(systemName: "plus") }
        }
        .appAction(.secondary)
        .disabled(shelf.adding)
    }
}

/// One imported LoRA with the user's notes, saved when a field loses focus.
@MainActor
private struct ImageLoRANotesCard: View {
    let entry: ImageLoRALibrary.Entry
    let onDelete: () -> Void
    @State private var draft: ImageLoRALibrary.Notes
    @FocusState private var editing: Bool

    init(entry: ImageLoRALibrary.Entry, onDelete: @escaping () -> Void) {
        self.entry = entry
        self.onDelete = onDelete
        _draft = State(initialValue: entry.notes)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(verbatim: entry.name)
                    .themedFont(.base, weight: .medium)
                    .lineLimit(1).truncationMode(.middle)
                    .help(Text(verbatim: entry.name))
                Spacer(minLength: 8)
                if let source = entry.sourceURL {
                    Link(destination: source) {
                        Text("Open source page", bundle: .module).underline()
                            .foregroundStyle(.appAccentText)
                    }
                    .themedFont(.small)
                    .help(Text(verbatim: source.absoluteString))
                }
                AppIconButton("trash", label: Text("Delete \(entry.name)", bundle: .module)) { onDelete() }
                    .appAction(.quiet, size: .small)
            }
            field(Text("Trigger words, separated by commas", bundle: .module), $draft.triggers)
            field(Text("Source link", bundle: .module), $draft.source)
        }
        .appCardSurface(padding: 12)
        .onChange(of: editing) { _, now in if !now { save() } }
        // Done can close the sheet while a field still has focus. A deleted
        // entry is gone by then and must not get its notes back.
        .onDisappear {
            if ImageLoRAShelf.shared.entries.contains(where: { $0.id == entry.id }) { save() }
        }
    }

    private func field(_ label: Text, _ value: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            label.themedFont(.tiny).foregroundStyle(.appSecondary).accessibilityHidden(true)
            TextField(text: value, prompt: Text(verbatim: "")) { label }
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
                .focused($editing)
                .onSubmit(save)
        }
    }

    private func save() { ImageLoRAShelf.shared.setNotes(draft, for: entry) }
}
