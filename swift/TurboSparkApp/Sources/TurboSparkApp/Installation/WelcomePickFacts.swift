import SwiftUI
import TurboSpark

/// The welcome screen's cell values, written once so the top pick, the table
/// and the narrow-width rows cannot disagree about what a number means.
///
/// Every "unknown" here is a word, never a zero: an unread header reports 0
/// bytes, and 0 reads as "fits easily" (`CountedSource`).
struct WelcomePickFacts {
    let pick: WelcomeModelPick

    private var rec: ModelRecommendation { pick.recommendation }

    // MARK: Released

    /// Month and year, because a Hub repository date can precede the public
    /// release by days or weeks (`released` in the catalog).
    var released: Text {
        guard let date = Self.releaseDate(pick.released) else {
            return Text("Unknown", bundle: .module)
        }
        // Text(_:format:) follows the view's locale, so the month is in the
        // app's language rather than the process locale.
        return Text(date, format: .dateTime.month(.abbreviated).year())
    }

    var releasedHelp: Text {
        Text("When the model's original repository was created on Hugging Face.", bundle: .module)
    }

    static func releaseDate(_ value: String?) -> Date? {
        guard let value else { return nil }
        // Local midnight, not UTC: formatting happens in the local zone, and a
        // UTC-midnight date on the 1st shows the previous month west of UTC.
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .current
        let parts = value.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 3 else { return nil }
        return calendar.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2]))
    }

    // MARK: Memory

    var memory: Text {
        guard let bytes = pick.memoryBytes else { return Text("Not sized", bundle: .module) }
        return Text(verbatim: MetricFormat.storage(bytes))
    }

    var memoryHelp: Text {
        guard pick.memoryBytes != nil else {
            return Text(LocalizedStringKey(ModelFitPresentation.of(.unknown).help), bundle: .module)
        }
        return Text("Memory the model reserves when it loads: its working cache, plus the expert cache for a mixture-of-experts model. The rest of its weights are read from disk.", bundle: .module)
    }

    // MARK: Disk

    var disk: Text { Text(verbatim: MetricFormat.storage(pick.diskBytes)) }

    var diskHelp: Text { Text("Space the download takes on disk", bundle: .module) }

    // MARK: Speed

    var speed: Text {
        guard let low = rec.toksPerSecondMin, let high = rec.toksPerSecondMax else {
            return Text("Not measured", bundle: .module)
        }
        let band = Int(low.rounded()) == Int(high.rounded())
            ? "\(Int(low.rounded()))"
            : "\(Int(low.rounded()))-\(Int(high.rounded()))"
        return Text("\(band) tok/s", bundle: .module)
    }

    /// Another chip's band is NAMED, never passed off as this Mac's
    /// (`ThroughputBand`).
    var speedHelp: Text {
        if rec.toksPerSecondMin != nil {
            return Text("Generation speed in tokens per second, measured on this chip", bundle: .module)
        }
        if let band = rec.throughput, !band.measuredOnThisChip {
            let low = Int(band.minTokensPerSecond.rounded())
            let high = Int(band.maxTokensPerSecond.rounded())
            return Text("Not measured on this Mac. Measured at \(low)-\(high) tok/s on \(band.chip).", bundle: .module)
        }
        return Text("Not measured on this Mac yet", bundle: .module)
    }

    // MARK: Context

    var context: Text {
        guard let tokens = pick.context else { return Text("Not sized", bundle: .module) }
        return Text(Int(tokens).formatted(.number.notation(.compactName)))
    }

    var contextHelp: Text {
        guard let tokens = pick.context else {
            return Text(LocalizedStringKey(ModelFitPresentation.of(.unknown).help), bundle: .module)
        }
        return Text("Holds up to \(Int(tokens).formatted()) tokens of conversation on this Mac", bundle: .module)
    }

}

/// "Runs here, not gated" for a row that has no frozen quality or memory row.
/// Text and a glyph, so it is not color alone.
struct WelcomeEvidenceLabel: View {
    let pick: WelcomeModelPick

    var body: some View {
        if pick.isUngated {
            Label {
                Text("Not fully tested", bundle: .module)
            } icon: {
                Image(systemName: "info.circle")
            }
            .themedFont(.tiny, weight: .medium)
            .foregroundStyle(.appSecondary)
            .lineLimit(1)
            .fixedSize()
            .help(Text("Installed and generated coherent text in TurboSpark's testing. No frozen quality or memory test yet.", bundle: .module))
        }
    }
}

/// The mixture-of-experts badge. Purple names a category, not a state
/// (DESIGN.md, Color).
struct WelcomeMoEBadge: View {
    let pick: WelcomeModelPick

    var body: some View {
        if ModelFeatureDescriptor.isKnownMoEFamily(pick.recommendation.family) {
            HStack(spacing: 3) {
                Image(systemName: "bolt.fill")
                    .accessibilityHidden(true)
                Text("MoE", bundle: .module)
            }
            .themedFont(.tiny, weight: .bold)
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 5)
            .padding(.vertical, 1.5)
            .background(Color.purple.opacity(0.18), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
            .foregroundStyle(Color.purple)
            .help(Text("Mixture of experts: only part of the model runs for each token, and the rest is read from disk as needed", bundle: .module))
        }
    }
}
