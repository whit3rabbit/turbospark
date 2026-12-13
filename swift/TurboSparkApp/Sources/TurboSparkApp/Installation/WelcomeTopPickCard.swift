import SwiftUI
import TurboSpark

/// The one model the welcome screen leads with: the newest that runs on this
/// Mac. A new user who wants "the latest thing I can run" needs nothing else,
/// so this card carries the screen's single primary action.
struct WelcomeTopPickCard: View {
    let pick: WelcomeModelPick
    @ObservedObject var model: AppModel
    var library: String?
    @Environment(\.appTheme) private var theme

    var body: some View {
        let facts = WelcomePickFacts(pick: pick)
        VStack(alignment: .leading, spacing: 12) {
            Label {
                Text("Newest model for your Mac", bundle: .module)
            } icon: {
                Image(systemName: "sparkles")
            }
            .themedFont(.small, weight: .semibold)
            .foregroundStyle(.appAccentText)
            .accessibilityAddTraits(.isHeader)

            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 16) {
                    WelcomeModelIdentity(pick: pick, logoSize: 44)
                        // Ahead of the Spacer, which otherwise takes an equal
                        // share and truncates a name that fits.
                        .layoutPriority(1)
                    Spacer(minLength: 12)
                    WelcomeInstallButton(pick: pick, model: model, library: library, prominent: true)
                }
                VStack(alignment: .leading, spacing: 12) {
                    WelcomeModelIdentity(pick: pick, logoSize: 44)
                    WelcomeInstallButton(pick: pick, model: model, library: library, prominent: true)
                }
            }

            // The same four facts the table shows, so the pick can be compared
            // with the list below it.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 20) { stats(facts) }
                VStack(alignment: .leading, spacing: 8) { stats(facts) }
            }
        }
        .appCardSurface(padding: 16)
        .overlay(
            RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                .stroke(.appAccent, lineWidth: 1)
        )
    }

    @ViewBuilder
    private func stats(_ facts: WelcomePickFacts) -> some View {
        stat(Text("Released", bundle: .module), facts.released, facts.releasedHelp)
        stat(Text("Memory", bundle: .module), facts.memory, facts.memoryHelp)
        stat(Text("Disk", bundle: .module), facts.disk, facts.diskHelp)
        stat(Text("Speed", bundle: .module), facts.speed, facts.speedHelp)
        stat(Text("Context", bundle: .module), facts.context, facts.contextHelp)
    }

    private func stat(_ title: Text, _ value: Text, _ help: Text) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            title
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)
            value
                .themedFont(.small, weight: .semibold)
                .monospacedDigit()
                .lineLimit(1)
        }
        .help(help)
        .accessibilityElement(children: .combine)
    }
}

/// Stands in for the top pick while the first header check is still sizing
/// models newer than any confirmed one, so the screen never names an older
/// model "newest" and then swaps it minutes later. It names what is being
/// checked; the confirmed models stay listed below.
struct WelcomePendingTopPickCard: View {
    let names: [String]
    let progress: ModelRecommendationProbeProgress

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label {
                Text("Checking the newest models for your Mac", bundle: .module)
            } icon: {
                Image(systemName: "sparkles")
            }
            .themedFont(.small, weight: .semibold)
            .foregroundStyle(.appAccentText)
            .accessibilityAddTraits(.isHeader)

            Text(verbatim: names.formatted(.list(type: .and)))
                .themedFont(.base, weight: .semibold)
                .fixedSize(horizontal: false, vertical: true)

            AppProgressBar(
                value: progress.total > 0 ? progress.fraction : nil,
                label: Text("Checking the newest models for your Mac", bundle: .module),
                size: .compact)

            Text("These are newer than the models confirmed below. The first check reads each model's header and can take a few minutes.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .appCardSurface(padding: 16)
        .overlay(
            RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                .stroke(.appAccent, lineWidth: 1)
        )
    }
}
