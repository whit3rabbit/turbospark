import SwiftUI
import TurboSpark

/// The Music page's primary action while the chosen settings need a download:
/// one press checks the space for every part, asks for every part's terms, and
/// then downloads them all and generates the song.
@MainActor
struct MusicDownloadAndRunButton: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController
    let parts: [AudioProfile]
    /// What keeps the song from running even with every part here, or nil.
    let blockedReason: Text?

    @State private var confirmingLowSpace = false
    @State private var showingTerms = false

    private var library: String? { model.installDestinations.libraryForInstall(selection: nil) }
    private var withTerms: [AudioProfile] { parts.filter { !$0.requiredAcknowledgments.isEmpty } }
    private var canQueue: Bool {
        parts.allSatisfy {
            let request = ModelDownload.Request.audio(identity: $0.identity)
            return model.isModelDownloadPending(request) || model.canQueueModelDownload(request)
        }
    }

    var body: some View {
        let decision = model.audioInstallDecision(for: parts, library: library)
        let size = MetricFormat.storage(parts.reduce(0) { $0 + $1.downloadBytes })
        let title = Text("Download and generate (\(size))", bundle: .module)
        VStack(alignment: .leading, spacing: 6) {
            AudioInstallDecisionReason(decision: decision)
            Button { request(decision) } label: {
                Label { title } icon: { Image(systemName: "arrow.down.circle") }
            }
            .appAction(.primary)
            .disabled(!controller.canDownloadAndRunMusic || !canQueue || decision.isBlocked)
            .help(blockedReason ?? title)
            .keyboardShortcut(.return, modifiers: .command)
            .alert(Text("Before downloading", bundle: .module), isPresented: $showingTerms) {
                Button(action: start) { Text("Accept and download", bundle: .module) }
                Button(role: .cancel) {} label: { Text("Cancel", bundle: .module) }
            } message: {
                Text(withTerms.map(AudioModelPickerView.acknowledgmentText).joined(separator: "\n\n"))
            }
        }
        .alert(Text("Install anyway?", bundle: .module), isPresented: $confirmingLowSpace) {
            Button(role: .cancel) {} label: { Text("Cancel", bundle: .module) }
            Button(action: proceed) { Text("Install", bundle: .module) }
        } message: {
            Text(verbatim: decision.reason ?? "")
        }
    }

    private func request(_ decision: ModelInstallDecision) {
        switch decision {
        case .blocked: return
        case .confirm: confirmingLowSpace = true
        case .allowed: proceed()
        }
    }

    private func proceed() {
        if withTerms.isEmpty { start() } else { showingTerms = true }
    }

    private func start() { controller.downloadAndRunMusic(parts, library: library) }
}
