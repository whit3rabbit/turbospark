import AppKit
import ImageIO
import SwiftUI

@MainActor
struct ImageGalleryCarousel: View {
    @ObservedObject var model: AppModel
    let reuse: (AppArtifact) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var selectedID: UUID
    @State private var confirmingTrash = false

    init(model: AppModel, initialID: UUID, reuse: @escaping (AppArtifact) -> Void) {
        self.model = model
        self.reuse = reuse
        _selectedID = State(initialValue: initialID)
    }

    private var artifacts: [AppArtifact] { model.savedImageArtifacts }
    private var index: Int { artifacts.firstIndex { $0.id == selectedID } ?? 0 }
    private var artifact: AppArtifact? { artifacts.indices.contains(index) ? artifacts[index] : nil }

    var body: some View {
        VStack(spacing: 18) {
            AppAdaptiveHeader {
                Text("Preview", bundle: .module)
                    .themedFont(.title3, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
            } actions: {
                if let artifact {
                    AppMenu {
                        ImageGalleryActions(model: model, artifact: artifact, reuse: {
                            reuse(artifact); dismiss()
                        }, requestTrash: { confirmingTrash = true })
                    } label: {
                        Label { Text("Image actions", bundle: .module) } icon: { Image(systemName: "ellipsis") }
                            .labelStyle(.iconOnly)
                    }
                    .appMenuAction()
                    .help(Text("Image actions", bundle: .module))
                    .accessibilityLabel(Text("Image actions", bundle: .module))
                }
                Button { dismiss() } label: { Text("Done", bundle: .module) }
                    .appAction(.secondary)
                    .keyboardShortcut(.cancelAction)
            }
            if let artifact {
                GalleryImage(
                    url: artifact.url,
                    label: Text(verbatim: artifact.imageRequest?.prompt ?? artifact.title))
                Text(verbatim: artifact.imageRequest?.prompt ?? artifact.title)
                    .themedFont(.base).textSelection(.enabled).lineLimit(4)
                    .help(Text(verbatim: artifact.imageRequest?.prompt ?? artifact.title))
                if let request = artifact.imageRequest {
                    HStack {
                        Text(verbatim: "\(request.width) x \(request.height)")
                        Text("Seed", bundle: .module)
                        Text(verbatim: String(request.seed)).textSelection(.enabled)
                    }
                    .themedFont(.tiny).foregroundStyle(.appSecondary)
                    if let loras = request.loras {
                        HStack {
                            Text("LoRA", bundle: .module)
                            Text(verbatim: loras
                                .map { "\($0.name) \(ImageLoRARows.label($0.strength))" }
                                .joined(separator: ", "))
                                .textSelection(.enabled)
                        }
                        .themedFont(.tiny).foregroundStyle(.appSecondary)
                    }
                }
                HStack(spacing: 20) {
                    AppIconButton("chevron.left", label: Text("Previous", bundle: .module)) {
                        selectedID = artifacts[index - 1].id
                    }
                    .appAction(.secondary)
                    .disabled(index == 0).keyboardShortcut(.leftArrow, modifiers: [])
                    Text(verbatim: "\(index + 1) / \(artifacts.count)").monospacedDigit()
                    AppIconButton("chevron.right", label: Text("Next", bundle: .module)) {
                        selectedID = artifacts[index + 1].id
                    }
                    .appAction(.secondary)
                    .disabled(index + 1 >= artifacts.count).keyboardShortcut(.rightArrow, modifiers: [])
                    Spacer()
                    // Same path as the actions menu: re-renders the saved
                    // request, its seed included. Starting it closes this
                    // sheet so the progress card is visible.
                    Button { model.regenerateImage(from: artifact) } label: {
                        Label { Text("Regenerate", bundle: .module) } icon: { Image(systemName: "arrow.clockwise") }
                    }
                    .appAction(.secondary)
                    .disabled(!model.canRegenerateImage(from: artifact))
                    Button { model.varyImage(from: artifact) } label: {
                        Label { Text("Vary", bundle: .module) } icon: { Image(systemName: "shuffle") }
                    }
                    .appAction(.secondary)
                    .help(Text("Same prompt and settings with a new random seed", bundle: .module))
                    .disabled(!model.canRegenerateImage(from: artifact))
                    Button { reuse(artifact); dismiss() } label: { Text("Use prompt", bundle: .module) }
                        .appAction(.primary)
                }
                .themedFont(.small)
            }
        }
        .padding(24)
        .frame(minWidth: 580, idealWidth: 800, maxWidth: 960, minHeight: 520, idealHeight: 720)
        .background(.appPage)
        .onChange(of: artifacts.map(\.id)) { old, new in
            if new.isEmpty { dismiss() }
            else if !new.contains(selectedID) {
                let previous = old.firstIndex(of: selectedID) ?? 0
                selectedID = new[min(previous, new.count - 1)]
            }
        }
        .confirmationDialog(Text("Move to Trash", bundle: .module), isPresented: $confirmingTrash) {
            Button(role: .destructive) {
                if let artifact {
                    model.trashGeneratedImages(ids: [artifact.id])
                    dismiss()
                }
            } label: {
                Text("Move to Trash", bundle: .module)
            }
            Button(role: .cancel) {
                confirmingTrash = false
            } label: {
                Text("Cancel", bundle: .module)
            }
        } message: {
            Text("Are you sure you want to move this image to the Trash?", bundle: .module)
        }
    }
}

/// One gallery image, decoded off the main thread. Reading it in `body`
/// decoded the full file again on every redraw of the sheet.
@MainActor
private struct GalleryImage: View {
    let url: URL?
    let label: Text

    private enum Phase { case loading, ready(CGImage), failed }
    /// `CGImage` is immutable; older SDKs do not mark it Sendable.
    private struct Decoded: @unchecked Sendable { let image: CGImage }
    @State private var phase = Phase.loading

    /// Past the sheet's largest size on a 2x display.
    nonisolated private static let maxPixels = 2_048

    var body: some View {
        Group {
            switch phase {
            case .loading: Color.clear
            case .ready(let image):
                Image(decorative: image, scale: 1).resizable().scaledToFit()
                    .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
                    .accessibilityElement()
                    .accessibilityLabel(label)
                    .accessibilityAddTraits(.isImage)
            case .failed:
                ContentUnavailableView {
                    Label { Text("Image unavailable", bundle: .module) } icon: { Image(systemName: "photo") }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .task(id: url) {
            guard let url else { phase = .failed; return }
            let decoded = await Task.detached(priority: .userInitiated) { Self.decode(url) }.value
            // The previous image stays up until this one is ready, so paging
            // does not flash.
            guard !Task.isCancelled else { return }
            phase = decoded.map { .ready($0.image) } ?? .failed
        }
    }

    nonisolated private static func decode(_ url: URL) -> Decoded? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPixels
              ] as CFDictionary)
        else { return nil }
        return Decoded(image: image)
    }
}
