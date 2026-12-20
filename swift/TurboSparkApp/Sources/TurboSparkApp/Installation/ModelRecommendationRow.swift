import SwiftUI
import TurboSpark

/// One welcome-screen model as a stacked row: the layout the table falls back
/// to when the scaled columns do not fit (narrow window, Extra Large text).
struct ModelRecommendationRow: View {
    let pick: WelcomeModelPick
    @ObservedObject var model: AppModel
    /// The library the install goes into (nil is This Mac). The list above the
    /// rows owns the menu that chose it.
    var library: String? = nil

    var body: some View {
        let facts = WelcomePickFacts(pick: pick)
        VStack(alignment: .leading, spacing: 6) {
            // The button moves under the name when both do not fit on one
            // line, so a narrow window never truncates the model name.
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 12) {
                    WelcomeModelIdentity(pick: pick, logoSize: 36)
                        // Ahead of the Spacer, which otherwise takes an equal
                        // share and truncates a name that fits.
                        .layoutPriority(1)
                    Spacer(minLength: 8)
                    WelcomeInstallButton(pick: pick, model: model, library: library, prominent: false)
                }
                VStack(alignment: .leading, spacing: 8) {
                    WelcomeModelIdentity(pick: pick, logoSize: 36)
                    WelcomeInstallButton(pick: pick, model: model, library: library, prominent: false)
                }
            }
            // Labelled facts: one line when they fit, otherwise one per line.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { factItems(facts) }
                VStack(alignment: .leading, spacing: 3) { factItems(facts) }
            }
            .themedFont(.tiny, weight: .medium)
            .foregroundStyle(.appSecondary)
        }
        .padding(.vertical, 8)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private func factItems(_ facts: WelcomePickFacts) -> some View {
        fact("calendar", Text("Released", bundle: .module), facts.released, facts.releasedHelp)
        fact("memorychip", Text("Memory", bundle: .module), facts.memory, facts.memoryHelp)
        fact("internaldrive", Text("Disk", bundle: .module), facts.disk, facts.diskHelp)
        fact("speedometer", Text("Speed", bundle: .module), facts.speed, facts.speedHelp)
        fact("text.alignleft", Text("Context", bundle: .module), facts.context, facts.contextHelp)
    }

    private func fact(_ symbol: String, _ title: Text, _ value: Text, _ help: Text) -> some View {
        HStack(spacing: 3) {
            Image(systemName: symbol).accessibilityHidden(true)
            title
            value.monospacedDigit()
        }
        .lineLimit(1)
        .help(help)
    }
}

/// Logo, alias, display name and badges: the leading cell of every
/// welcome-screen row.
struct WelcomeModelIdentity: View {
    let pick: WelcomeModelPick
    var logoSize: CGFloat = 32

    var body: some View {
        let rec = pick.recommendation
        let visuals = ModelFamilyVisuals.resolve(alias: rec.alias, family: rec.family ?? "", name: rec.name)
        HStack(alignment: .center, spacing: 10) {
            ModelLogoView(visuals: visuals, size: logoSize, cornerRadius: logoSize / 4)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(verbatim: rec.alias)
                        .themedFont(.small, weight: .bold)
                        // Two lines before cutting: names differ at both ends.
                        .lineLimit(2)
                        .truncationMode(.middle)
                        .fixedSize(horizontal: false, vertical: true)
                        .help(Text(verbatim: rec.alias))
                        // The name is what the user picks by, so the badges
                        // give way first in a narrow column.
                        .layoutPriority(1)
                    WelcomeMoEBadge(pick: pick)
                    // Every listed row runs, and most fully in memory, so
                    // only a verdict worth noticing (streams, tight) is shown.
                    if rec.verdict != .resident {
                        ModelFitVerdictPill(verdict: rec.verdict, compact: true)
                    }
                }
                Text(verbatim: rec.name)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .help(Text(verbatim: rec.name))
                if pick.isUngated || pick.variantCount > 1 {
                    // Kept off the name line so a long label never squeezes
                    // the model name in the column layout.
                    HStack(spacing: 8) {
                        WelcomeEvidenceLabel(pick: pick)
                        if pick.variantCount > 1 {
                            Text("Other versions in the Model Hub: \(pick.variantCount - 1)", bundle: .module)
                                .themedFont(.micro)
                                .foregroundStyle(.appSecondary)
                                .lineLimit(1)
                        }
                    }
                }
            }
        }
    }
}

/// Install & Start for one pick. `prominent` is the screen's single primary
/// action (the top pick); every list row is secondary and small
/// (DESIGN.md, Action hierarchy).
struct WelcomeInstallButton: View {
    let pick: WelcomeModelPick
    @ObservedObject var model: AppModel
    var library: String?
    var prominent: Bool

    private var alias: String { pick.recommendation.alias }
    private var disabled: Bool { model.isRunning || !model.canInstall(alias: alias) }

    var body: some View {
        let button = Button {
            model.installModel(alias: alias, library: library)
        } label: {
            Label { Text("Install & Start", bundle: .module) } icon: { Image(systemName: "arrow.down.circle.fill") }
        }
        .disabled(disabled)
        .help(disabled
            ? Text("Unavailable while this model is already downloading or a reply is being generated", bundle: .module)
            : Text("Downloads the model and starts a new chat with it", bundle: .module))
        .accessibilityLabel(Text("Install and start \(alias)", bundle: .module))

        if prominent {
            button
                .appAction(.primary)
                .appPrimaryGlow(!disabled)
        } else {
            button
                .appAction(.secondary, size: .small)
        }
    }
}
