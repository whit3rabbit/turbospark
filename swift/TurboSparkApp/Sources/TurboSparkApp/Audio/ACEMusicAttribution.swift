import AppKit
import SwiftUI

/// The credit ACE Music V1 Flash's license asks for (Section 3): the words
/// "ACE Music" linked to their site, where songs are made or played and on the
/// About panel. It must stay visible, at secondary text size or larger, so it
/// is never placed behind a disclosure or a hover.
@MainActor
struct ACEMusicAttribution: View {
    nonisolated static let name = "ACE Music"
    nonisolated static let site = URL(string: "https://acemusic.ai")!
    /// The pinned license, readable before the download that contains it.
    nonisolated static let license = URL(
        string: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE")!

    var body: some View {
        FlowLayout(spacing: 4, lineSpacing: 4) {
            Text("ACE Music V1 Flash model by:", bundle: .module)
                .foregroundStyle(.appSecondary)
            Link(destination: Self.site) {
                Text(verbatim: Self.name).underline().foregroundStyle(.appAccentText)
            }
            .help(Text(verbatim: Self.site.absoluteString))
        }
        .themedFont(.small)
    }

    /// The one way to open the About panel, so every menu shows the credit.
    static func showAboutPanel() {
        NSApplication.shared.orderFrontStandardAboutPanel(options: [.credits: aboutCredits()])
    }

    /// The same line as the About panel's credits.
    static func aboutCredits() -> NSAttributedString {
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        let base: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
            // The panel shows credits in a system text view, which the app
            // theme does not reach.
            .foregroundColor: NSColor.textColor,
            .paragraphStyle: style
        ]
        let credits = NSMutableAttributedString(
            string: AppStrings.localized("ACE Music V1 Flash model by:") + " ", attributes: base)
        credits.append(NSAttributedString(
            string: name, attributes: base.merging([.link: site]) { $1 }))
        return credits
    }
}
