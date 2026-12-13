import SwiftUI
import TurboSpark

/// Hardware scan summary card showing detected Apple Silicon hardware, RAM, and working set.
struct HardwareScanCard: View {
    let telemetry: SystemTelemetry?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "memorychip")
                    .themedFont(.base, weight: .semibold)
                    .foregroundStyle(.appAccent)
                    .help(Text("Apple Silicon unified memory and hardware analysis", bundle: .module))
                    .accessibilityHidden(true)
                Text("Hardware & Memory Analysis", bundle: .module)
                    .themedFont(.base, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Text("Detected", bundle: .module)
                    .themedFont(.tiny, weight: .bold)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(.appSuccessTint, in: Capsule())
                    .foregroundStyle(.appSuccess)
                    .accessibilityHidden(true)
            }

            Divider()

            HStack(spacing: 16) {
                statItem(
                    label: "Apple Silicon Chip",
                    value: telemetry?.chip ?? "Apple Silicon",
                    icon: "cpu"
                )

                Divider()

                statItem(
                    label: "Physical RAM",
                    value: MetricFormat.memory(telemetry?.physicalMemoryBytes),
                    icon: "chart.bar.fill"
                )

                if let ws = telemetry?.recommendedWorkingSetBytes {
                    Divider()
                    statItem(
                        label: "Working Set Budget",
                        value: MetricFormat.memory(ws),
                        icon: "gauge.with.needle"
                    )
                }
            }
        }
        .padding(16)
        .background(
            .appSurface,
            in: RoundedRectangle(cornerRadius: 14)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(.appBorder.opacity(0.6), lineWidth: 0.5)
        )
    }

    /// `label` is a catalog key; `value` is a reading and renders as written.
    private func statItem(label: LocalizedStringKey, value: String, icon: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .accessibilityHidden(true)
                Text(label, bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }
            Text(verbatim: value)
                .themedFont(.base, weight: .semibold)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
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
        .padding(16)
        .background(.appAccent.opacity(0.1), in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(.appAccent.opacity(0.35), lineWidth: 1)
        )
    }
}
