import SwiftUI

/// The description header's menu of starting points: styles, which keep the
/// lyrics draft, and complete examples, which replace it.
@MainActor
struct MusicStyleMenu: View {
    @ObservedObject var controller: AudioWorkspaceController
    /// An example waiting for the user to agree to lose their lyrics.
    @State private var pending: MusicStylePreset?

    var body: some View {
        AppMenu {
            Section {
                ForEach(MusicStyleCatalog.styles) { preset in
                    Button { apply(preset) } label: { Text(verbatim: preset.name) }
                }
            } header: {
                Text("Styles", bundle: .module)
            }
            Section {
                ForEach(MusicStyleCatalog.examples) { preset in
                    Button {
                        if controller.recipe.wouldLoseLyrics(applying: preset) {
                            pending = preset
                        } else {
                            apply(preset)
                        }
                    } label: { Text(verbatim: preset.name) }
                }
            } header: {
                Text("Examples with lyrics", bundle: .module)
            }
        } label: {
            Label { Text("Styles", bundle: .module) } icon: { Image(systemName: "music.note.list") }
        }
        .appMenuAction(size: .small, quiet: true)
        .disabled(controller.isBusy)
        .help(Text("Start from a style or a complete example.", bundle: .module))
        .confirmationDialog(
            Text("Replace your lyrics?", bundle: .module),
            isPresented: Binding(get: { pending != nil }, set: { if !$0 { pending = nil } }),
            presenting: pending
        ) { preset in
            Button(role: .destructive) { apply(preset) } label: { Text("Replace", bundle: .module) }
            Button(role: .cancel) {} label: { Text("Cancel", bundle: .module) }
        } message: { _ in
            Text("The example brings its own lyrics, so your draft will be lost.", bundle: .module)
        }
    }

    private func apply(_ preset: MusicStylePreset) {
        controller.recipe.apply(preset, family: controller.selectedProfile?.family)
    }
}
