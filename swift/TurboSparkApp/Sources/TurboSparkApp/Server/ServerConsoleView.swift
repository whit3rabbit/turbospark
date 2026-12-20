import AppKit
import SwiftUI
import TurboSpark

/// The request log.
///
/// **ONE ROW PER REQUEST, NOT ONE PER EVENT.** Four events describe a
/// request and a reader wants the request. The raw events are still there
/// underneath -- `AppModel.serverEventLog` -- and are what an expanded row
/// shows, but the default reading is the thing that happened.
struct ServerConsoleView: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    @State private var search = ""
    @State private var showErrorsOnly = false
    @State private var paused = false
    @State private var frozenRecords: [ServerRequestRecord] = []
    @State private var frozenEvents: [ServerEvent] = []
    @State private var expanded: Set<UInt64> = []
    @State private var modelFilter: String?
    @State private var copiedAll = false
    @State private var copiedRecordID: UInt64?

    private var rows: [ServerRequestRecord] {
        var records = (paused ? frozenRecords : model.serverMetrics.records).reversed().map { $0 }
        if showErrorsOnly {
            records = records.filter(\.isError)
        }
        if let modelFilter {
            records = records.filter { $0.servedModel == modelFilter }
        }
        let query = search.trimmingCharacters(in: .whitespaces).lowercased()
        if !query.isEmpty {
            records = records.filter {
                $0.path.lowercased().contains(query)
                    || ($0.servedModel ?? "").lowercased().contains(query)
                    || ($0.requestedModel ?? "").lowercased().contains(query)
                    || ($0.errorMessage ?? "").lowercased().contains(query)
                    || "\($0.status ?? 0)".contains(query)
            }
        }
        return records
    }

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            if rows.isEmpty {
                Group {
                    if model.serverMetrics.records.isEmpty {
                        Text("No traffic yet.", bundle: .module)
                    } else {
                        Text("Nothing matches.", bundle: .module)
                    }
                }
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(rows) { record in
                            row(record)
                            Divider()
                        }
                    }
                }
            }
        }
        .background(.appElevated.opacity(0.4))
        // The picker only shows for 2+ served models, so a filter on a model
        // that is no longer served (after a restart) would be invisible and
        // stuck. Stale expanded ids would also open unrelated new rows.
        .onChange(of: model.serverMetrics.servingModels) { _, serving in
            if let filter = modelFilter, !serving.contains(filter) {
                modelFilter = nil
                expanded.removeAll()
            }
        }
    }

    private var toolbar: some View {
        HStack(spacing: 10) {
            Text("Console", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .foregroundStyle(.appSecondary)

            AppSearchField(text: $search, prompt: Text("Filter", bundle: .module), minWidth: 80, idealWidth: 140, maxWidth: 200)

            Toggle(isOn: $showErrorsOnly) {
                Text("Errors only", bundle: .module)
            }
                .toggleStyle(.checkbox)
                .themedFont(.small)

            if model.serverMetrics.servingModels.count > 1 {
                AppPicker(selection: $modelFilter) {
                    Text("All models", bundle: .module).tag(String?.none)
                    ForEach(model.serverMetrics.servingModels, id: \.self) { name in
                        Text(verbatim: name).tag(String?.some(name))
                    }
                } label: { Text("Model", bundle: .module) }
                .pickerStyle(.menu)
                .controlSize(.small)
                .labelsHidden()
                .frame(minWidth: 80, maxWidth: 160)
            }

            Spacer()

            if model.serverMetrics.droppedEvents > 0 {
                Label {
                    Text("\(String(model.serverMetrics.droppedEvents)) events dropped", bundle: .module)
                } icon: {
                    Image(systemName: "exclamationmark.triangle")
                }
                    .themedFont(.small)
                    .foregroundStyle(.appWarning)
                    .help(Text("The engine's buffer overran while this pane was not polling. Those rows are gone rather than delayed.", bundle: .module))
            }

            Button {
                if !paused {
                    frozenRecords = model.serverMetrics.records
                    frozenEvents = model.serverEventLog
                }
                paused.toggle()
            } label: {
                Label {
                    paused ? Text("Resume", bundle: .module) : Text("Pause", bundle: .module)
                } icon: {
                    Image(systemName: paused ? "play.fill" : "pause.fill")
                }
                .labelStyle(.iconOnly)
            }
            .buttonStyle(.borderless)
            .frame(minWidth: 20, minHeight: 20).contentShape(Rectangle())
            .help(paused ? Text("Resume", bundle: .module) : Text("Pause console display. Metrics continue updating.", bundle: .module))

            Button {
                copyAll()
            } label: {
                Label {
                    Text("Copy the visible rows as JSON", bundle: .module)
                } icon: {
                    Image(systemName: copiedAll ? "checkmark" : "doc.on.doc")
                        .foregroundStyle(copiedAll ? AnyShapeStyle(.appSuccess) : AnyShapeStyle(.appSecondary))
                }
                .labelStyle(.iconOnly)
            }
            .buttonStyle(.borderless)
            .frame(minWidth: 20, minHeight: 20).contentShape(Rectangle())
            .help(copiedAll ? Text("Copied visible rows as JSON", bundle: .module) : Text("Copy the visible rows as JSON", bundle: .module))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private func row(_ record: ServerRequestRecord) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                Text(verbatim: statusText(record))
                    .font(theme.code(.small, weight: .semibold))
                    .foregroundStyle(statusColor(record))
                    .fixedSize().frame(minWidth: 34, alignment: .leading)

                Text(verbatim: record.method)
                    .font(theme.code(.small))
                    .foregroundStyle(.appSecondary)
                    .fixedSize().frame(minWidth: 38, alignment: .leading)

                Text(verbatim: record.path)
                    .font(theme.code(.small))
                    .lineLimit(1)

                if record.isError, let err = record.errorMessage, !err.isEmpty {
                    Text(verbatim: err)
                        .font(theme.code(.small))
                        .foregroundStyle(.appDanger.opacity(0.85))
                        .lineLimit(1)
                }

                Spacer(minLength: 8)

                if let served = record.servedModel {
                    Text(verbatim: served)
                        .themedFont(.small)
                        .foregroundStyle(.appSecondary)
                        .lineLimit(1)
                }
                if record.stream {
                    Image(systemName: "dot.radiowaves.right")
                        .themedFont(.micro)
                        .foregroundStyle(.appSecondary)
                        .help(Text("Streamed", bundle: .module))
                        .accessibilityLabel(Text("Streamed", bundle: .module))
                }
                if let tokens = record.newTokens, tokens > 0 {
                    Text(verbatim: "\(tokens) tok")
                        .themedFont(.small)
                        .monospacedDigit()
                        .foregroundStyle(.appSecondary)
                }
                if let duration = record.durationMs {
                    Text(verbatim: "\(duration) ms")
                        .themedFont(.small)
                        .monospacedDigit()
                        .foregroundStyle(.appSecondary)
                        .fixedSize().frame(minWidth: 62, alignment: .trailing)
                }

                Button {
                    copyRowAction(record)
                } label: {
                    Label {
                        record.isError
                            ? Text("Copy error or request summary", bundle: .module)
                            : Text("Copy request summary", bundle: .module)
                    } icon: {
                        Image(systemName: copiedRecordID == record.id ? "checkmark" : "doc.on.doc")
                            .themedFont(.micro)
                            .foregroundStyle(copiedRecordID == record.id ? AnyShapeStyle(.appSuccess) : AnyShapeStyle(.appSecondary))
                    }
                    .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .frame(minWidth: 20, minHeight: 20).contentShape(Rectangle())
            .help(record.isError ? Text("Copy error or request summary", bundle: .module) : Text("Copy request summary", bundle: .module))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 5)
            .contentShape(Rectangle())
            .onTapGesture {
                if expanded.contains(record.id) {
                    expanded.remove(record.id)
                } else {
                    expanded.insert(record.id)
                }
            }
            .contextMenu {
                if let err = record.errorMessage, !err.isEmpty {
                    Button {
                        copyText(err)
                        model.showToast(AppStrings.localized("Copied error message"), style: .info)
                    } label: { Text("Copy Error Message", bundle: .module) }
                }
                Button {
                    copyRecordSummary(record)
                    model.showToast(AppStrings.localized("Copied request summary"), style: .info)
                } label: { Text("Copy Request Log Line", bundle: .module) }
                Button {
                    copyRecordAsJSON(record)
                    model.showToast(AppStrings.localized("Copied request as JSON"), style: .info)
                } label: { Text("Copy Request as JSON", bundle: .module) }
                Button {
                    copyText(record.path)
                    model.showToast(AppStrings.localized("Copied path"), style: .info)
                } label: { Text("Copy Path", bundle: .module) }
            }

            if expanded.contains(record.id) {
                detail(record)
            }
        }
        .textSelection(.enabled)
    }

    private func detail(_ record: ServerRequestRecord) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if record.isError {
                errorBox(record)
            }

            if let requested = record.requestedModel, requested != record.servedModel {
                detailLine(Text("asked for", bundle: .module), Text(verbatim: requested))
            }
            if let served = record.servedModel { detailLine(Text("served by", bundle: .module), Text(verbatim: served)) }
            if let prompt = record.promptTokens {
                detailLine(Text("prompt", bundle: .module), Text("\(String(prompt)) tokens", bundle: .module))
            }
            if let tokens = record.newTokens {
                detailLine(Text("generated", bundle: .module), Text("\(String(tokens)) tokens", bundle: .module))
            }
            if let prefill = record.prefillSeconds {
                detailLine(Text("prefill", bundle: .module), Text(verbatim: String(format: "%.3f s", prefill)))
            }
            if let decode = record.decodeSeconds {
                detailLine(Text("decode", bundle: .module), Text(verbatim: String(format: "%.3f s", decode)))
            }
            if let rate = record.tokensPerSecond {
                detailLine(Text("rate", bundle: .module), Text(verbatim: String(format: "%.1f tok/s", rate)))
            }
            if let queued = record.queuedSeconds {
                detailLine(
                    Text("queued", bundle: .module), Text(verbatim: String(format: "%.3f s", queued)),
                    help: Text("Waiting for the runner. One turn at a time per model.", bundle: .module))
            }
            // The stop reason is the engine's own token (stop, length, ...).
            if let reason = record.stopReason { detailLine(Text("stopped", bundle: .module), Text(verbatim: reason)) }
            if record.generations > 1 {
                detailLine(
                    Text("generations", bundle: .module), Text(verbatim: "\(record.generations)"),
                    help: Text("The tool-call guardrails re-asked. Both turns really ran.", bundle: .module))
            }

            let matchingEvents = (paused ? frozenEvents : model.serverEventLog).filter { $0.requestID == record.id }
            if !matchingEvents.isEmpty {
                rawEventsBox(matchingEvents)
            }
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
        .padding(.leading, 34)
    }

    private func errorBox(_ record: ServerRequestRecord) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.appDanger)
                    .imageScale(.small)
                Text("Error Details (HTTP \(statusText(record)))", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                    .foregroundStyle(.appDanger)

                Spacer()

                if let err = record.errorMessage, !err.isEmpty {
                    Button {
                        copyText(err)
                        model.showToast(AppStrings.localized("Copied error message"), style: .info)
                    } label: {
                        Label { Text("Copy error message", bundle: .module) } icon: {
                            Image(systemName: "doc.on.doc").themedFont(.micro)
                        }
                        .labelStyle(.iconOnly)
                    }
                    .buttonStyle(.borderless)
                    .help(Text("Copy error message", bundle: .module))
                }
            }

            if let err = record.errorMessage, !err.isEmpty {
                Text(verbatim: err)
                    .font(theme.code(.small))
                    .foregroundStyle(.appDanger.opacity(0.95))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
                    .background(.appDanger.opacity(0.08))
                    .cornerRadius(4)
            } else {
                Text("Request failed with HTTP status \(statusText(record)).", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }
        }
        .padding(6)
        .background(.appDanger.opacity(0.04))
        .cornerRadius(6)
    }

    private func rawEventsBox(_ events: [ServerEvent]) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text("Raw Events (\(events.count))", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                    .foregroundStyle(.appSecondary)
                Spacer()
                Button {
                    copyEvents(events)
                    model.showToast(AppStrings.localized("Copied \(events.count) events"), style: .info)
                } label: {
                    Label { Text("Copy raw events", bundle: .module) } icon: {
                        Image(systemName: "doc.on.doc").themedFont(.micro)
                    }
                    .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .help(Text("Copy raw events", bundle: .module))
            }
            ForEach(Array(events.enumerated()), id: \.offset) { _, ev in
                // Raw engine events, the same lines Copy puts on the clipboard.
                Text(verbatim: eventDescription(ev))
                    .font(theme.code(.small))
                    .foregroundStyle(.appSecondary)
                    .textSelection(.enabled)
            }
        }
        .padding(6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.appSurface.opacity(0.4))
        .cornerRadius(4)
    }

    private func detailLine(_ label: Text, _ value: Text, help: Text? = nil) -> some View {
        HStack(spacing: 6) {
            label
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
                .frame(minWidth: 78, alignment: .leading)
            value
                .font(theme.code(.small))
                .textSelection(.enabled)
            if let help {
                Image(systemName: "questionmark.circle")
                    .themedFont(.micro)
                    .foregroundStyle(.appSecondary)
                    .help(help)
                    .accessibilityLabel(help)
            }
        }
    }

    private func statusText(_ record: ServerRequestRecord) -> String {
        record.status.map(String.init) ?? "..."
    }

    private func statusColor(_ record: ServerRequestRecord) -> Color {
        guard let status = record.status else { return theme.secondaryText }
        if status >= 500 { return theme.danger }
        if status >= 400 { return theme.warning }
        return theme.success
    }

    private func recordToDictionary(_ record: ServerRequestRecord) -> [String: Any] {
        var object: [String: Any] = [
            "id": record.id,
            "method": record.method,
            "path": record.path,
        ]
        object["status"] = record.status.map { Int($0) }
        object["durationMs"] = record.durationMs.map { Int($0) }
        object["requestedModel"] = record.requestedModel
        object["servedModel"] = record.servedModel
        object["error"] = record.errorMessage
        object["promptTokens"] = record.promptTokens.map { Int($0) }
        object["newTokens"] = record.newTokens.map { Int($0) }
        object["prefillSeconds"] = record.prefillSeconds
        object["decodeSeconds"] = record.decodeSeconds
        object["stopReason"] = record.stopReason
        return object.compactMapValues { $0 }
    }

    private func copyAll() {
        let payload = rows.map { recordToDictionary($0) }
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
        else { return }
        copyText(String(decoding: data, as: UTF8.self))
        TSMotion.animate(TSMotion.hover) {
            copiedAll = true
        }
        model.showToast(AppStrings.localized("Copied \(rows.count) requests to clipboard"), style: .info)
        Task {
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            TSMotion.animate(TSMotion.hover) {
                copiedAll = false
            }
        }
    }

    private func copyRowAction(_ record: ServerRequestRecord) {
        if let err = record.errorMessage, !err.isEmpty {
            copyText(err)
            model.showToast(AppStrings.localized("Copied error message"), style: .info)
        } else {
            copyRecordSummary(record)
            model.showToast(AppStrings.localized("Copied request summary"), style: .info)
        }
        TSMotion.animate(TSMotion.hover) {
            copiedRecordID = record.id
        }
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            TSMotion.animate(TSMotion.hover) {
                if copiedRecordID == record.id {
                    copiedRecordID = nil
                }
            }
        }
    }

    private func copyRecordAsJSON(_ record: ServerRequestRecord) {
        let dict = recordToDictionary(record)
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
        else { return }
        copyText(String(decoding: data, as: UTF8.self))
    }

    private func copyRecordSummary(_ record: ServerRequestRecord) {
        var summary = "[\(record.method) \(record.path)] Status: \(statusText(record))"
        if let duration = record.durationMs {
            summary += " (\(duration) ms)"
        }
        if let err = record.errorMessage, !err.isEmpty {
            summary += " - Error: \(err)"
        }
        copyText(summary)
    }

    private func copyEvents(_ events: [ServerEvent]) {
        let text = events.map(eventDescription).joined(separator: "\n")
        copyText(text)
    }

    private func eventDescription(_ event: ServerEvent) -> String {
        switch event {
        case let .requestStarted(id, atMs, method, path):
            return "[\(atMs)ms] #\(id) started: \(method) \(path)"
        case let .requestRouted(id, requested, served, stream):
            let asked = requested.map { " (asked \($0))" } ?? ""
            return "#\(id) routed: \(served)\(asked), stream=\(stream)"
        case let .generated(id, model, promptTokens, newTokens, prefill, decode, stopReason, _, _):
            return "#\(id) generated (\(model)): \(promptTokens) in, \(newTokens) out (\(String(format: "%.2fs", prefill)) prefill, \(String(format: "%.2fs", decode)) decode, stop: \(stopReason))"
        case let .requestFinished(id, status, durationMs, error):
            let err = error.map { " - Error: \($0)" } ?? ""
            return "#\(id) finished: status \(status), duration \(durationMs)ms\(err)"
        case let .modelAttached(atMs, model):
            return "[\(atMs)ms] Model attached: \(model)"
        case let .modelDetached(atMs, model):
            return "[\(atMs)ms] Model detached: \(model)"
        case let .unknown(kind):
            return "Unknown event: \(kind)"
        }
    }

    private func copyText(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}
