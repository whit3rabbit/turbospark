import Foundation
import TurboSpark

/// Why the Embeddings tab's Attach is unavailable, stated next to it.
enum EmbeddingAttachBlock: Equatable {
    case serverStopped
    case noSelection
    case busy
    case alreadyAttached
    /// The probe refused the family; the reason comes from Rust.
    case refused(String)
}

extension AppModel {
    /// Attached ids that serve `/v1/embeddings`.
    var serverEmbeddingModelIDs: [String] { serverInfo?.embeddingModels ?? [] }

    /// Attached ids that are not embedding models: what the Text tab lists.
    var serverTextModelIDs: [String] {
        let embedding = Set(serverEmbeddingModelIDs)
        return (serverInfo?.models ?? []).filter { !embedding.contains($0) }
    }

    nonisolated static func embeddingAttachBlock(
        serverRunning: Bool, selection: String, probe: EmbeddingProbe?, busy: Bool,
        attached: [String], idsByArgument: [String: String] = [:]
    ) -> EmbeddingAttachBlock? {
        let key = selection.trimmingCharacters(in: .whitespacesAndNewlines)
        guard serverRunning else { return .serverStopped }
        guard !key.isEmpty else { return .noSelection }
        if busy { return .busy }
        if embeddingIsAttached(key, attached: attached, idsByArgument: idsByArgument) {
            return .alreadyAttached
        }
        if let probe, !probe.runnable { return .refused(probe.refusedBecause ?? "") }
        return nil
    }

    /// An alias is its own id. A folder is matched only through the id its own
    /// attach returned: another folder with the same name has the same id but
    /// is not attached.
    nonisolated static func embeddingIsAttached(
        _ argument: String, attached: [String], idsByArgument: [String: String]
    ) -> Bool {
        attached.contains(idsByArgument[argument] ?? argument)
    }

    /// One id serves one argument, so an earlier argument with the same id is
    /// forgotten.
    func recordEmbeddingAttach(argument: String, id: String) {
        serverEmbeddingIDsByArgument = serverEmbeddingIDsByArgument.filter { $0.value != id }
        serverEmbeddingIDsByArgument[argument] = id
    }

    /// Attaches an embedding model (pinned alias or directory) to the
    /// running server. The blocking C call runs off the main actor; polling
    /// and Stop wait for it (see `serverEmbeddingAttachInFlight`).
    func attachEmbeddingModelToServer(_ input: String) {
        let arg = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let server, !arg.isEmpty, !serverBusy else { return }
        serverBusy = true
        serverEmbeddingAttachInFlight = true
        Task {
            let result = await Task.detached {
                Result(catching: { try server.attachEmbeddingModel(arg) })
            }.value
            serverEmbeddingAttachInFlight = false
            serverBusy = false
            if self.server === server {
                if case .success(let id) = result { recordEmbeddingAttach(argument: arg, id: id) }
                refreshServerInfo()
                switch result {
                case .success(let id):
                    showToast(AppStrings.localized("Serving \(id)"), style: .success)
                case .failure(let error):
                    let msg = AppStrings.localized(
                        "Could not serve \(arg): \(error.localizedDescription)")
                    self.error = msg
                    showToast(msg, style: .error)
                }
            }
            if serverStopAfterEmbeddingAttach {
                serverStopAfterEmbeddingAttach = false
                stopServer()
            }
        }
    }
}
