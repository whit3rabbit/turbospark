import SwiftUI
import TurboSpark

/// Words as they are spoken, while a take records with streaming live text.
/// Committed text is never revised; the word still being heard is shown
/// apart from it. Announces state changes, not each word.
@MainActor
struct AudioLiveTextView: View {
    @ObservedObject var live: AudioLiveText
    /// The Record page keeps live text short under its controls; a
    /// Speech-to-Text mode gives it the pane.
    var maxHeight: CGFloat = 220
    @ObservedObject private var appearance = AppearanceManager.shared
    @Environment(\.accessibilityReduceMotion) private var systemReduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let status = live.status {
                Label {
                    Text(status).fixedSize(horizontal: false, vertical: true)
                } icon: {
                    Image(systemName: live.isStreaming ? "hourglass" : "exclamationmark.circle").accessibilityHidden(true)
                }
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
            }
            if let cleaning = live.cleaningStatus {
                Label {
                    Text(cleaning).fixedSize(horizontal: false, vertical: true)
                } icon: {
                    Image(systemName: "exclamationmark.circle").accessibilityHidden(true)
                }
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
            }
            if !live.text.isEmpty || live.isStreaming {
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 0) {
                            transcript
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Color.clear.frame(height: 1).id(Self.end)
                        }
                        .padding(10)
                    }
                    .frame(minHeight: 72, maxHeight: maxHeight)
                    .background(.appPage, in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius))
                    .overlay { RoundedRectangle(cornerRadius: AppMetrics.controlRadius).stroke(.appBorder, lineWidth: 1) }
                    .onChange(of: live.text) { _, _ in
                        TSMotion.animate(TSMotion.select) {
                            proxy.scrollTo(Self.end, anchor: .bottom)
                        }
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel(Text("Live transcript", bundle: .module))
            }
        }
    }

    private static let end = "live-text-end"

    @ViewBuilder private var transcript: some View {
        if live.text.isEmpty && live.isStreaming {
            Text("Listening...", bundle: .module).foregroundStyle(.appSecondary)
        } else if let open = live.openWord, !open.isEmpty {
            // The word still being heard, lighter, so the line keeps moving
            // between commits without claiming the word is settled.
            Text(verbatim: live.text) + Text(verbatim: (live.text.isEmpty ? "" : " ") + open).foregroundStyle(.appSecondary)
        } else {
            Text(verbatim: live.text)
        }
    }
}

/// Live text's model and why a take will or will not stream, with the
/// download when the model is missing. A disabled state always says why.
@MainActor
struct AudioLiveTextModelRow: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController

    private var download: ModelDownload? {
        controller.liveTextProfile.flatMap { model.audioDownload(for: $0) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let reason = controller.liveStreamingUnavailableReason {
                Label { Text(reason).fixedSize(horizontal: false, vertical: true) } icon: {
                    Image(systemName: "text.bubble").accessibilityHidden(true)
                }
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
                if let profile = controller.liveTextProfile, controller.liveTextModelPath == nil, profile.capabilities.canRun {
                    if let download, !download.status.isTerminal {
                        AppProgressBar(value: download.fractionDone, label: Text("Downloading the live text model", bundle: .module), size: .compact)
                    } else {
                        Button { controller.installLiveTextModel() } label: {
                            Label {
                                Text("Download live text model (\(ByteCountFormatter.string(fromByteCount: Int64(profile.downloadBytes), countStyle: .file)))", bundle: .module)
                            } icon: { Image(systemName: "arrow.down.circle") }
                        }
                        .appAction(.secondary, size: .small)
                        .disabled(!model.canQueueModelDownload(.audio(identity: profile.identity)) || controller.hasRecordingActivity)
                    }
                }
            } else {
                Label {
                    Text("Words appear as you speak, about a second behind (English).", bundle: .module)
                        .fixedSize(horizontal: false, vertical: true)
                } icon: { Image(systemName: "text.bubble.fill").accessibilityHidden(true) }
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
                if controller.offersLiveNoiseReduction { noiseReduction }
                else if let profile = controller.liveNoiseReductionDownloadProfile { noiseReductionDownload(profile) }
            }
        }
    }

    /// In place of the setting until the realtime voice isolator is
    /// installed: what it does, then its download. The setting replaces this
    /// row when the install lands.
    @ViewBuilder private func noiseReductionDownload(_ profile: AudioProfile) -> some View {
        Label {
            Text("Reduce background noise in live text with the realtime voice isolator.", bundle: .module)
                .fixedSize(horizontal: false, vertical: true)
        } icon: { Image(systemName: "waveform").accessibilityHidden(true) }
        .themedFont(.small)
        .foregroundStyle(.appSecondary)
        if let download = model.audioDownload(for: profile), !download.status.isTerminal {
            AppProgressBar(value: download.fractionDone, label: Text("Downloading \(profile.displayName)", bundle: .module), size: .compact)
        } else {
            Button { controller.installLiveNoiseReductionModel() } label: {
                Label {
                    Text("Download \(profile.displayName) (\(ByteCountFormatter.string(fromByteCount: Int64(profile.downloadBytes), countStyle: .file)))", bundle: .module)
                } icon: { Image(systemName: "arrow.down.circle") }
            }
            .appAction(.secondary, size: .small)
            .disabled(!model.canQueueModelDownload(.audio(identity: profile.identity)) || controller.isBusy || controller.hasRecordingActivity)
        }
    }

    /// Shown only with the realtime voice isolator installed and runnable.
    /// It applies when a take starts, so it is locked while one runs.
    private var noiseReduction: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: Binding(get: { controller.reduceLiveNoise }, set: { controller.reduceLiveNoise = $0 })) {
                Text("Reduce background noise", bundle: .module)
            }
            .disabled(controller.hasRecordingActivity)
            .help(controller.hasRecordingActivity
                ? Text("Change this before you start recording.", bundle: .module)
                : Text("Live text hears your microphone with background noise reduced. The saved recording keeps the original audio.", bundle: .module))
            Text("Live text hears your microphone with background noise reduced. The saved recording keeps the original audio.", bundle: .module)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
