import AppKit
import SwiftUI
import TurboSpark

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Welcome and initial setup view displayed when no local models are detected.
/// Scans system hardware, leads with the newest model that runs here, and
/// lists the rest in a sortable table.
@MainActor
struct ModelInstallView: View {
    @ObservedObject var model: AppModel
    @Environment(\.appTheme) private var theme
    @State private var recommendations: [ModelRecommendation] = []
    @State private var isLoadingRecommendations = true
    @State private var recommendationProgress: ModelRecommendationProbeProgress?
    @State private var recommendationError: String?
    /// Header probing that runs after the offline rows are shown, so rows the
    /// offline table cannot size (a frozen row at another context) still get
    /// a verdict. Nil when it is not running.
    @State private var backgroundProbe: ModelRecommendationProbeProgress?
    @State private var sort = WelcomeLens.latest.sort
    /// The library the user picked for the install. Nil follows the default
    /// (requirement 2.2). Per install: it is not remembered across launches.
    @State private var destination: String?

    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                headerSection
                HardwareSummary(telemetry: model.telemetry)
                if ModelStorageManager.isLMStudioDirectoryPresent(customPath: model.lmStudioDirectory) {
                    lmStudioDetectedBanner
                }
                if model.isInstallingModel {
                    ActiveInstallCard(model: model)
                }

                recommendationsSection
                utilityActionsRow
            }
            // Wide enough that the hardware stats and recommendation rows use
            // the pane instead of sitting in a narrow strip; this screen only
            // shows for an empty chat with nothing installed.
            .frame(maxWidth: (920 * AppMetrics.textScale(theme)).rounded())
            .padding(.horizontal, 24)
            .padding(.vertical, 32)
            .frame(maxWidth: .infinity)
        }
        // Keep native buttons and segmented controls on the app's live font
        // family and size even when their labels do not declare a role.
        .themedFont(.small)
        .task(id: model.fitRecommendationConfigurationID) {
            await loadRecommendations()
        }
    }

    // MARK: - Header & Identity

    private var lmStudioDetectedBanner: some View {
        HStack(spacing: 12) {
            Image(systemName: "shippingbox.fill")
                .themedFont(.title2)
                .foregroundStyle(.appSecondary)
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 2) {
                Text("LM Studio Library Detected", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                Text("Found models at ~/.lmstudio/models. TurboSpark can run your LM Studio models directly without copying files.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }

            Spacer()

            Button {
                model.enableLMStudioDetection = true
                model.persistSettings()
                model.refreshModels()
                model.showToast(AppStrings.localized("Scanned LM Studio models folder"), style: .success)
            } label: {
                Text("Scan LM Studio", bundle: .module)
            }
            .appAction(.secondary, size: .small)
        }
        .appCardSurface(padding: 14)
    }

    private var headerSection: some View {
        VStack(spacing: 8) {
            // The app's own icon, as Apple's welcome windows open.
            Image(nsImage: NSApplication.shared.applicationIconImage)
                .resizable()
                .frame(width: 72, height: 72)
                .accessibilityHidden(true)

            Text("Welcome to TurboSpark", bundle: .module)
                .themedFont(.title, weight: .bold)
                .accessibilityAddTraits(.isHeader)

            Text("No local models found in ~/.turbospark. Choose a recommended model below to start.", bundle: .module)
                .themedFont(.base)
                .foregroundStyle(.appSecondary)
                .multilineTextAlignment(.center)
        }
    }

    // MARK: - Recommendations Section

    private var recommendationsSection: some View {
        VStack(alignment: .leading, spacing: 16) {
            // Where an install from this list goes: only when there is a choice
            // (requirement 2.1). A drive with no models yet is a library too.
            InstallDestinationPicker(model: model, selection: $destination)

            if isLoadingRecommendations {
                ModelRecommendationLoadingView(progress: recommendationProgress)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 24)
            } else if let recommendationError {
                VStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle")
                        .themedFont(.title2)
                        .foregroundStyle(AppAttention.color)
                    Text(recommendationError)
                        .themedFont(.small)
                        .foregroundStyle(.appSecondary)
                        .multilineTextAlignment(.center)
                    Button {
                        Task { await loadRecommendations() }
                    } label: {
                        Text("Refresh", bundle: .module)
                    }
                    .appAction(.secondary, size: .small)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 24)
            } else if picks.isEmpty {
                AppEmptyState(
                    systemImage: "sparkles",
                    title: Text("No model in the catalog fits this Mac yet", bundle: .module)
                ) {
                    Button {
                        model.openModelHub()
                    } label: {
                        Text("Browse Full Model Hub", bundle: .module)
                    }
                    .appAction(.secondary, size: .small)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 24)
            } else {
                let library = model.installDestinations.libraryForInstall(selection: destination)
                let top = WelcomeModelPicks.topPick(picks)
                let unchecked = backgroundProbe == nil ? [] : WelcomeModelPicks.uncheckedNewer(
                    recommendations: recommendations, catalog: model.catalog, than: top?.released)
                if let backgroundProbe, !unchecked.isEmpty {
                    WelcomePendingTopPickCard(names: unchecked, progress: backgroundProbe)
                } else if let top {
                    WelcomeTopPickCard(pick: top, model: model, library: library)
                }
                WelcomeModelTable(
                    picks: picks, sort: $sort, model: model, library: library,
                    // The card above already shows the probe while it waits on a
                    // newer model; one progress bar at a time.
                    probing: unchecked.isEmpty ? backgroundProbe : nil)
            }
        }
    }

    // MARK: - Bottom Utility Actions

    private var utilityActionsRow: some View {
        HStack(spacing: 12) {
            Button {
                model.refreshModels()
                Task { await loadRecommendations() }
            } label: {
                Label { Text("Rescan Storage", bundle: .module) } icon: { Image(systemName: "arrow.clockwise") }
            }
            .appAction(.secondary)
            .help(Text("Rescans local model directories and reloads recommendations", bundle: .module))

            Button {
                ModelLocationPicker.choose(for: model)
            } label: {
                Label { Text("Choose Existing Model Folder...", bundle: .module) } icon: { Image(systemName: "folder") }
            }
            .appAction(.secondary)
            .help(Text("Select an existing model directory", bundle: .module))

            Spacer()

            Button {
                model.openModelHub()
            } label: {
                Label { Text("Browse Full Model Hub", bundle: .module) } icon: { Image(systemName: "square.grid.2x2") }
            }
            .appAction(.secondary)
            .help(Text("Open the model catalog", bundle: .module))
        }
        .padding(.top, 4)
    }

    // MARK: - Helpers

    /// One row per model that runs here, in the engine's order.
    private var picks: [WelcomeModelPick] {
        WelcomeModelPicks.picks(recommendations: recommendations, catalog: model.catalog)
    }

    private func loadRecommendations() async {
        let configurationID = model.fitRecommendationConfigurationID
        isLoadingRecommendations = true
        recommendationProgress = nil
        recommendationError = nil
        do {
            let rows = try await model.loadFitRecommendations { completed, total in
                guard configurationID == model.fitRecommendationConfigurationID else { return }
                recommendationProgress = ModelRecommendationProbeProgress(
                    completed: completed,
                    total: total)
            }
            guard !Task.isCancelled,
                  configurationID == model.fitRecommendationConfigurationID else { return }
            recommendations = rows
            recommendationProgress = nil
            isLoadingRecommendations = false
            await probeUnsizedRows(after: rows, configurationID: configurationID)
        } catch {
            guard !Task.isCancelled,
                  configurationID == model.fitRecommendationConfigurationID else { return }
            recommendations = []
            recommendationProgress = nil
            recommendationError = error.localizedDescription
            isLoadingRecommendations = false
        }
    }

    /// Reads every checkpoint header when the offline table left a row
    /// unsized, and swaps in the result. The offline rows stay on screen
    /// meanwhile; a failed probe (no network) keeps them and says nothing,
    /// because what is shown is still true.
    private func probeUnsizedRows(after rows: [ModelRecommendation], configurationID: String) async {
        guard rows.contains(where: { $0.verdict == .unknown }) else { return }
        backgroundProbe = ModelRecommendationProbeProgress(completed: 0, total: 0)
        defer { backgroundProbe = nil }
        do {
            let probed = try await model.loadFitRecommendations(probeAlways: true) { completed, total in
                guard configurationID == model.fitRecommendationConfigurationID else { return }
                backgroundProbe = ModelRecommendationProbeProgress(completed: completed, total: total)
            }
            guard !Task.isCancelled,
                  configurationID == model.fitRecommendationConfigurationID,
                  !probed.isEmpty else { return }
            recommendations = probed
        } catch {
            // Keep the offline rows. A cancelled task is a newer load's turn.
        }
    }
}

struct ModelRecommendationProbeProgress: Equatable {
    let completed: UInt32
    let total: UInt32

    var fraction: Double {
        guard total > 0 else { return 0 }
        return min(1, Double(completed) / Double(total))
    }
}

struct ModelRecommendationLoadingView: View {
    let progress: ModelRecommendationProbeProgress?

    var body: some View {
        VStack(spacing: 8) {
            if let progress, progress.total > 0 {
                AppProgressBar(value: progress.fraction,
                               label: Text("Calculating hardware fit recommendations...", bundle: .module))
                Text(MetricFormat.percent(progress.fraction * 100))
                    .themedFont(.tiny)
                    .monospacedDigit()
                    .foregroundStyle(.appSecondary)
            } else {
                AppProgressBar(value: nil, label: Text("Calculating hardware fit recommendations...", bundle: .module))
            }
            Text("Calculating hardware fit recommendations...", bundle: .module)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
        }
        .frame(maxWidth: 360)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Calculating hardware fit recommendations...", bundle: .module))
    }
}
