import SwiftUI
import TurboSpark

/// The chip, memory and working set the recommendations below are computed
/// from. One quiet line, not a card: it explains the list, it is not a choice.
struct HardwareSummary: View {
    let telemetry: SystemTelemetry?

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 20) { facts }
            VStack(spacing: 6) { facts }
        }
        .themedFont(.small)
        .help(Text("Apple Silicon unified memory and hardware analysis", bundle: .module))
    }

    @ViewBuilder private var facts: some View {
        fact(Text("Apple Silicon Chip", bundle: .module), telemetry?.chip ?? "Apple Silicon", icon: "cpu")
        fact(Text("Physical RAM", bundle: .module),
             MetricFormat.memory(telemetry?.physicalMemoryBytes), icon: "memorychip")
        if let budget = telemetry?.recommendedWorkingSetBytes {
            fact(Text("Working Set Budget", bundle: .module), MetricFormat.memory(budget), icon: "gauge.with.needle")
        }
    }

    private func fact(_ label: Text, _ value: String, icon: String) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon).foregroundStyle(.appSecondary).accessibilityHidden(true)
            label.foregroundStyle(.appSecondary)
            Text(verbatim: value).fontWeight(.medium).monospacedDigit()
        }
        .lineLimit(1)
        .fixedSize()
        .accessibilityElement(children: .combine)
    }
}

/// Progress card displayed when a model installation/download is active.
struct ActiveInstallCard: View {
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Group {
                        if let stage = model.installStageText {
                            Text(stage)
                        } else {
                            Text("Downloading model files", bundle: .module)
                        }
                    }
                    .themedFont(.base, weight: .semibold)
                }
                Spacer()
                Button(action: model.cancelInstall) { Text("Cancel", bundle: .module) }
                    .appAction(.secondary, size: .small)
                    .help(Text("Cancel model download", bundle: .module))
                    .accessibilityLabel(Text("Cancel Download", bundle: .module))
                    .accessibilityHint(Text(
                        "Cancels the download; nothing is kept, and the model can be re-installed after the cancelled walk exits",
                        bundle: .module))
            }

            if let fraction = model.installProgressFraction {
                AppProgressBar(value: fraction, label: Text("Download progress", bundle: .module),
                               animated: !model.isInstallPaused)

                HStack {
                    if let downloaded = model.installDownloadedBytes, let total = model.installTotalBytes {
                        Text("\(MetricFormat.storage(downloaded)) of \(MetricFormat.storage(total))", bundle: .module)
                    }
                    Spacer()
                    Text(verbatim: MetricFormat.percent(fraction * 100))
                }
                .themedFont(.small).monospacedDigit()
                .foregroundStyle(.appSecondary)
            }
        }
        .appCardSurface(padding: 16)
    }
}
