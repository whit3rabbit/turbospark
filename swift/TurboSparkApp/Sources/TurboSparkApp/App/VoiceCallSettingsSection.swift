import AppKit
import SwiftUI

/// OC-08: the one setting for voice call mode. Off by default. Turning it on
/// adds the Call button beside the composer and a menu item; it asks for
/// nothing from macOS. The microphone prompt appears only when the user
/// presses Call and chooses Allow.
@MainActor
struct VoiceCallSettingsSection: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    /// Read on appear from the Core Audio device list, which opens no input.
    @State private var microphones: [MicrophoneSelection.Device] = []

    var body: some View {
        Section(header: Text("Voice call", bundle: .module)) {
            Toggle(isOn: Binding(
                get: { model.voiceCallEnabled },
                set: { model.setVoiceCallEnabled($0) })
            ) {
                Text("Voice call mode", bundle: .module)
            }
            .settingsControl("Voice call mode", pane: .general, timing: .immediate)
            Text(
                "Adds a Call button beside the message box. Speak, review the text it writes, press Send, and the reply is read aloud with the system voice. Everything runs on this Mac and no audio is saved. The microphone is used only while a call is open.",
                bundle: .module
            )
            .font(theme.ui(.small))
            .foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
            microphonePicker
            callVoiceSettings

            Toggle(isOn: Binding(
                get: { model.voiceCallAutoSendEnabled },
                set: { model.setVoiceCallAutoSendEnabled($0) })
            ) {
                Text("Auto-send voice utterances", bundle: .module)
            }
            .disabled(!model.voiceCallEnabled)
            .settingsControl("Auto-send voice utterances", pane: .general, timing: .immediate)
            Text(
                "Experimental: it can still make mistakes. Off by default. When on, the loaded model on this Mac checks each finished sentence and sends it only if it is clearly a complete request to the assistant. Anything that mentions running, deleting, sending, paying or changing settings, and anything unclear, still waits in the message box for you to press Send. Nothing leaves this Mac.",
                bundle: .module
            )
            .font(theme.ui(.small))
            .foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
            // Push to talk: auto-send only considers speech said while Talk is on.
            Text(
                "Only speech you say while Talk is on can be sent automatically: hold Talk in the call panel, or press it once to keep talking and again to stop. Anything said while Talk is off waits in the message box for you to press Send.",
                bundle: .module
            )
            .font(theme.ui(.small))
            .foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
            deciderModelPicker
            if model.voiceCallAutoSendEnabled, model.session == nil,
               model.voiceCallDeciderResolution.dedicatedCandidate == nil {
                Text(
                    "No model is loaded, so spoken text stays in the message box until you load one.",
                    bundle: .module
                )
                .font(theme.ui(.small))
                .foregroundStyle(.appWarning)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// The call's input, saved by device UID. A saved device that is not
    /// connected shows Default (which is what a call then uses) plus a note,
    /// and stays saved for when it returns.
    @ViewBuilder
    private var microphonePicker: some View {
        let resolution = model.voiceCallMicrophoneResolution(available: microphones)
        AppPicker(selection: Binding<String?>(
            get: { resolution.savedDeviceMissing ? nil : model.voiceCallMicrophoneUID },
            set: { model.setVoiceCallMicrophoneUID($0) })
        ) {
            Text("Default microphone", bundle: .module).tag(String?.none)
            ForEach(microphones) { device in
                Text(verbatim: device.name).tag(Optional(device.uid))
            }
        } label: {
            Text("Microphone", bundle: .module)
        }
        .disabled(!model.voiceCallEnabled)
        .settingsControl("Microphone", pane: .general, timing: .immediate)
        .onAppear { microphones = model.voiceCallMicrophones() }
        // A device plugged in while Settings was in the background shows up
        // when the user switches back.
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            microphones = model.voiceCallMicrophones()
        }
        if resolution.savedDeviceMissing {
            Text(
                "The microphone you chose is not connected, so calls use the default microphone.",
                bundle: .module
            )
            .font(theme.ui(.small))
            .foregroundStyle(.appWarning)
            .fixedSize(horizontal: false, vertical: true)
        }
        if model.voiceCallEnabled {
            MicrophoneTestMeter(
                deviceID: resolution.deviceID,
                blocked: model.voiceCallActive,
                accessHint: Text(
                    "To test the input level, allow microphone access first. TurboSpark asks when you start a call.",
                    bundle: .module))
        }
    }

    /// Echo cancellation, the reply voice, and persona mode. Each writes the
    /// whole `VoiceCallVoiceSettings` value back through one setter.
    @ViewBuilder
    private var callVoiceSettings: some View {
        let voice = model.voiceCallVoice
        Toggle(isOn: voiceBinding(\.echoCancellation)) {
            Text("Echo cancellation", bundle: .module)
        }
        .disabled(!model.voiceCallEnabled)
        .settingsControl("Echo cancellation", pane: .general, timing: .immediate)
        Text(
            "Uses macOS voice processing so the call does not hear its own reply and you can talk over it. It works with the default microphone. With another microphone, use headphones.",
            bundle: .module
        )
        .font(theme.ui(.small))
        .foregroundStyle(.appSecondary)
        .fixedSize(horizontal: false, vertical: true)

        AppPicker(selection: voiceBinding(\.engine)) {
            Text("System voice", bundle: .module).tag(VoiceCallVoiceEngine.system)
            Text(verbatim: "Qwen3-TTS").tag(VoiceCallVoiceEngine.qwen3)
            Text(verbatim: "Breeze TTS 2").tag(VoiceCallVoiceEngine.breeze)
        } label: {
            Text("Call voice", bundle: .module)
        }
        .disabled(!model.voiceCallEnabled)
        .settingsControl("Call voice", pane: .general, timing: .immediate)
        switch voice.engine {
        case .system:
            EmptyView()
        case .qwen3:
            let voices = model.voiceCallQwenVoices()
            if voices.isEmpty {
                note(Text(
                    "The installed Qwen3-TTS voices are listed after the Audio workspace has been opened. Until then the call uses the first preset voice.",
                    bundle: .module))
            } else {
                AppPicker(selection: Binding(
                    get: { VoiceCallVoiceChoice.qwenVoice(saved: voice.qwenVoice, available: voices) ?? "" },
                    set: { var next = model.voiceCallVoice; next.qwenVoice = $0; model.setVoiceCallVoice(next) })
                ) {
                    ForEach(voices, id: \.self) { name in Text(verbatim: name).tag(name) }
                } label: {
                    Text("Voice", bundle: .module)
                }
                .disabled(!model.voiceCallEnabled)
            }
        case .breeze:
            AppPicker(selection: voiceBinding(\.breezeSpeaker)) {
                ForEach(0..<10, id: \.self) { speaker in Text(verbatim: "S\(speaker)").tag(speaker) }
            } label: {
                Text("Speaker", bundle: .module)
            }
            .disabled(!model.voiceCallEnabled)
            note(Text("Breeze TTS 2 may be used only for research and non-commercial purposes.", bundle: .module))
        }
        if voice.engine != .system {
            note(Text(
                "The model voice reads each sentence after the reply has finished, and stays loaded only while a call is open. Install it in Audio first. If it is missing or does not fit in memory beside the chat model, the call uses the system voice.",
                bundle: .module))
        }

        Toggle(isOn: voiceBinding(\.persona)) {
            Text("Persona call mode", bundle: .module)
        }
        .disabled(!model.voiceCallEnabled)
        .settingsControl("Persona call mode", pane: .general, timing: .immediate)
        Text(
            "Experimental. The call becomes a conversation: the model answers first, keeps its replies short, and asks whether you are still there after a long silence. Each finished sentence is sent without pressing Send, with tools turned off, so nothing runs on this Mac. It works in a local chat outside a project, and the chat's system prompt sets the character.",
            bundle: .module
        )
        .font(theme.ui(.small))
        .foregroundStyle(.appSecondary)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func voiceBinding<Value>(_ keyPath: WritableKeyPath<VoiceCallVoiceSettings, Value>) -> Binding<Value> {
        Binding(
            get: { model.voiceCallVoice[keyPath: keyPath] },
            set: { var next = model.voiceCallVoice; next[keyPath: keyPath] = $0; model.setVoiceCallVoice(next) })
    }

    private func note(_ text: Text) -> some View {
        text
            .font(theme.ui(.small))
            .foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// The model that answers the auto-send check. Automatic is the loaded
    /// chat model; a chosen model loads only while a call with auto-send on is
    /// open, and never downloads anything.
    @ViewBuilder
    private var deciderModelPicker: some View {
        let candidates = model.voiceCallDeciderCandidates
        let resolution = model.voiceCallDeciderResolution
        AppPicker(selection: Binding<String?>(
            get: { resolution.dedicatedCandidate?.installId },
            set: { model.setVoiceCallDeciderModelID($0) })
        ) {
            Text("Automatic (the loaded chat model)", bundle: .module).tag(String?.none)
            ForEach(candidates) { candidate in
                Text(verbatim: "\(candidate.alias) (\(Self.sizeText(candidate.bytes)))")
                    .tag(Optional(candidate.installId))
            }
        } label: {
            Text("Decider model", bundle: .module)
        }
        .disabled(!model.voiceCallEnabled || !model.voiceCallAutoSendEnabled)
        .settingsControl("Decider model", pane: .general, timing: .immediate)
        Text(
            "Automatic uses the loaded chat model. Or pick a small installed model: it loads only while a call with auto-send is open, unloads when the call ends or after a few idle minutes, and until it is loaded spoken text waits in the message box. Nothing is downloaded.",
            bundle: .module
        )
        .font(theme.ui(.small))
        .foregroundStyle(.appSecondary)
        .fixedSize(horizontal: false, vertical: true)
        if resolution.note == .savedModelUnavailable {
            Text(
                "The model you chose is no longer available, so the loaded chat model is used instead.",
                bundle: .module
            )
            .font(theme.ui(.small))
            .foregroundStyle(.appWarning)
            .fixedSize(horizontal: false, vertical: true)
        }
        if resolution.dedicatedCandidate != nil {
            VoiceCallDeciderStatusNote(host: model.voiceCallDeciderHost)
        }
    }

    private static func sizeText(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }
}

/// Observes the host so a failed load shows without reopening Settings.
@MainActor
private struct VoiceCallDeciderStatusNote: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var host: VoiceCallDeciderHost

    var body: some View {
        switch host.status {
        case .failed(.tooLarge):
            note("This model is too large to keep beside the chat model, so spoken text stays in the message box.")
        case .failed:
            note("The decider model did not load, so spoken text stays in the message box.")
        case .unloaded, .loading, .ready:
            EmptyView()
        }
    }

    private func note(_ key: LocalizedStringKey) -> some View {
        Text(key, bundle: .module)
            .font(theme.ui(.small))
            .foregroundStyle(.appWarning)
            .fixedSize(horizontal: false, vertical: true)
    }
}
