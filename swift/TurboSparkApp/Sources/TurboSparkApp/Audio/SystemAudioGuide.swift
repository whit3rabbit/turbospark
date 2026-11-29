import AppKit
import SwiftUI

// System audio runs through a process tap whose grant the app cannot read, so
// the app explains the grant and shows where macOS keeps it.

/// Why the grant exists, in plain words.
struct SystemAudioReason: View {
    var body: some View {
        Text("System audio is any sound your Mac plays: calls, videos, music, and other apps. Because TurboSpark could record all of it, macOS asks you to allow it first.", bundle: .module)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// Where to turn the grant on: the steps, a picture of the list, and a button
/// that opens it.
struct SystemAudioSteps: View {
    /// The picture is a 2x capture, so this is its size on screen.
    static let pictureWidth: CGFloat = 474
    static let pictureURL = Bundle.module.url(forResource: "SystemAudioSettings", withExtension: "png")
    private static let picture = pictureURL.flatMap { NSImage(contentsOf: $0) }

    @Environment(\.appTheme) private var theme
    var maxPictureWidth = SystemAudioSteps.pictureWidth
    let openSettings: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("In System Settings, open Privacy & Security, then Screen & System Audio Recording. Under System Audio Recording Only, turn on TurboSpark. If it is not listed, press + and add it.", bundle: .module)
                .fixedSize(horizontal: false, vertical: true)
            if let picture = Self.picture {
                Image(nsImage: picture)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: maxPictureWidth * AppMetrics.textScale(theme))
                    .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous).strokeBorder(.appBorder))
                    .accessibilityLabel(Text("System Settings list named System Audio Recording Only, with TurboSpark turned on", bundle: .module))
            }
            Button(action: openSettings) { Text("Open System Settings", bundle: .module) }
                .appAction(.secondary, size: .small)
        }
    }
}

/// Any Audio's standing note: the reason always, the steps behind a
/// disclosure that starts open until the user has been past the explanation.
@MainActor
struct SystemAudioAccessNote: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var permissions: RecordingPermissions
    @State private var expanded: Bool?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            SystemAudioReason()
            DisclosureGroup(isExpanded: Binding(
                get: { expanded ?? (permissions.state(.systemAudio) == .notDetermined) },
                set: { expanded = $0 })) {
                // Smaller than in the sheet: the list and detail share the
                // window with this.
                SystemAudioSteps(maxPictureWidth: 380) { permissions.openSystemAudioSettings() }
                    .padding(.top, 6)
            } label: {
                Text("How to allow system audio", bundle: .module).themedFont(.small, weight: .medium)
            }
        }
        .themedFont(.small)
        .foregroundStyle(.appSecondary)
        .frame(maxWidth: 560 * AppMetrics.textScale(theme))
        .frame(maxWidth: .infinity)
    }
}

/// A refused tap records silence rather than failing, so a take that has
/// heard nothing from the system says so while it can still be restarted.
@MainActor
struct SystemAudioSilenceHint: View {
    /// Long enough for a call or a video to make a sound.
    nonisolated static let delay: Double = 8

    nonisolated static func shows(capturing: Bool, heard: Bool, paused: Bool, seconds: Double) -> Bool {
        capturing && !heard && !paused && seconds >= delay
    }

    @ObservedObject private var permissions = RecordingPermissions.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label {
                Text("No system audio heard yet. If something is playing, check System Settings.", bundle: .module)
                    .fixedSize(horizontal: false, vertical: true)
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.appWarning).accessibilityHidden(true)
            }
            Button { permissions.openSystemAudioSettings() } label: { Text("Open System Settings", bundle: .module) }
                .appAction(.secondary, size: .small)
        }
        .themedFont(.small)
        .onAppear {
            AccessibilityNotification.Announcement(
                AppStrings.localized("No system audio heard yet. If something is playing, check System Settings.")).post()
        }
    }
}
