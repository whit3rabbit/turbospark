import SwiftUI

/// The license terms of an image model, in one place so every surface that
/// offers the download shows the same words. Empty for permissive models.
@MainActor
struct ImageModelTerms: View {
    let family: String

    /// Pinned, because the mflux conversion ships no license file of its own.
    nonisolated static let animaLicense = URL(
        string: "https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md")!

    nonisolated static func applies(to family: String) -> Bool {
        family.hasPrefix("qwen-image-2.1") || family == "anima-turbo"
    }

    var body: some View {
        if family.hasPrefix("qwen-image-2.1") {
            // The Qwen Research License allows research and evaluation use
            // only and asks derivative products to say they are built with
            // Qwen, so this is shown before the download.
            terms(Text("Qwen Research License: research and evaluation use only, no commercial use. Built with Qwen.", bundle: .module))
        } else if family == "anima-turbo" {
            VStack(alignment: .leading, spacing: 4) {
                // NVIDIA's Open Model License asks for the Cosmos credit.
                terms(Text("CircleStone Labs Non-Commercial License: no commercial use of the model. You may use the images you make commercially. Built on NVIDIA Cosmos.", bundle: .module))
                Link(destination: Self.animaLicense) {
                    Text("Read the license", bundle: .module).underline()
                        .foregroundStyle(.appAccentText)
                }
                .themedFont(.tiny)
                .help(Text(verbatim: Self.animaLicense.absoluteString))
            }
        }
    }

    private func terms(_ text: Text) -> some View {
        text
            .themedFont(.tiny)
            .foregroundStyle(AppAttention.color)
            .fixedSize(horizontal: false, vertical: true)
    }
}
