import Foundation

/// The private folder a chat's file and shell tools work in when the chat has
/// no project folder.
///
/// The requirement this replaces was a refusal, and it was there because the
/// two roots tried before it were unsafe: the process directory is `/` for a
/// Finder launch, which makes path containment a no-op, and the home directory
/// holds SSH keys, browser profiles and tokens. An empty folder that belongs
/// to one chat has neither problem, and every containment, risk and approval
/// check runs on it unchanged.
///
/// - One folder per chat, so one chat's tools do not work among another's files.
/// - Inside the profile's own store root, which needs no macOS privacy grant
///   (`~/Documents` would prompt) and follows `TURBOSPARK_STATE_DIR`.
/// - A temporary (ghost) chat gets a folder under the temp directory that is
///   deleted when the chat ends or the app quits.
///
/// Files here are written by the model, so this URL is a WORKING DIRECTORY and
/// never a `projectURL`: skills, hooks, agents, custom tools and MCP config are
/// not looked up in it, or a model could write its own configuration.
enum ChatWorkingFolder {
    private static let lock = NSLock()
    /// Chats seen while temporary. Kept because the ghost mark is lifted just
    /// before the chat is deleted, and its folder must still be found then.
    private nonisolated(unsafe) static var temporaryChats: Set<UUID> = []
    private nonisolated(unsafe) static var removedChats: Set<UUID> = []

    static var persistentRoot: URL {
        AppStorageRoot.directory.appendingPathComponent("chat-folders", isDirectory: true)
    }

    /// Per process, so quitting one copy of the app cannot delete the folders
    /// of another that is still running.
    static let temporaryRoot: URL = FileManager.default.temporaryDirectory
        .appendingPathComponent(
            "TurboSpark-temporary-chats-\(ProcessInfo.processInfo.processIdentifier)",
            isDirectory: true)

    /// Where `chatID`'s folder is or would be. Creates nothing.
    static func location(for chatID: UUID) -> URL {
        lock.withLock { folder(for: chatID).url }
    }

    /// `chatID`'s folder, created on first use. Nil when the chat was deleted
    /// or the folder cannot be made, and then the tool call is refused.
    static func url(for chatID: UUID) -> URL? {
        lock.withLock {
            guard !removedChats.contains(chatID) else { return nil }
            let url = folder(for: chatID).url
            try? FileManager.default.createDirectory(
                at: url, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            return isRealDirectory(url) ? url : nil
        }
    }

    /// `chatID`'s folder when it is already on disk.
    static func existing(for chatID: UUID) -> URL? {
        let url = location(for: chatID)
        return isRealDirectory(url) ? url : nil
    }

    /// Retires a deleted chat's folder. Files the model made can be work the
    /// user wants, so a folder with content goes to the Trash; an empty one,
    /// and a temporary chat's, is deleted. A folder that cannot be moved stays
    /// where it is: leaving a file behind is better than losing one.
    static func remove(
        chatID: UUID,
        trash: (URL) throws -> Void = { url in
            // A test run must never fill the user's real Trash.
            if AppStorageRoot.isRunningTests {
                try FileManager.default.removeItem(at: url)
            } else {
                try FileManager.default.trashItem(at: url, resultingItemURL: nil)
            }
        }
    ) {
        lock.withLock {
            let folder = folder(for: chatID)
            removedChats.insert(chatID)
            temporaryChats.remove(chatID)
            guard isRealDirectory(folder.url) else { return }
            let contents = try? FileManager.default.contentsOfDirectory(atPath: folder.url.path)
            do {
                if folder.isTemporary || contents?.isEmpty == true {
                    try FileManager.default.removeItem(at: folder.url)
                } else {
                    try trash(folder.url)
                }
            } catch {
                NSLog("TurboSpark: a deleted chat's working folder was left in place: %@",
                      error.localizedDescription)
            }
        }
    }

    /// Deletes every temporary chat's folder. Called when the app quits.
    static func removeTemporaryFolders() {
        lock.withLock {
            try? FileManager.default.removeItem(at: temporaryRoot)
        }
    }

    /// Call with the lock held.
    private static func folder(for chatID: UUID) -> (url: URL, isTemporary: Bool) {
        if AppHookExecutionEngine.isGhostSession(chatID.uuidString) { temporaryChats.insert(chatID) }
        let isTemporary = temporaryChats.contains(chatID)
        let root = isTemporary ? temporaryRoot : persistentRoot
        return (root.appendingPathComponent(chatID.uuidString, isDirectory: true), isTemporary)
    }

    /// `lstat`, so a symlink planted at the folder's path is refused rather
    /// than followed to wherever it points.
    private static func isRealDirectory(_ url: URL) -> Bool {
        var info = stat()
        return lstat(url.path, &info) == 0 && (info.st_mode & S_IFMT) == S_IFDIR
    }
}

extension AppToolRegistry {
    /// The folder a call's paths and commands resolve against: the project's,
    /// or the chat's own when there is no project folder. Nil with neither,
    /// which refuses the call. The one place this is decided.
    static func workingRoot(project: AppProject?, chatID: UUID?) -> URL? {
        project?.rootDirectoryURL ?? chatID.flatMap(ChatWorkingFolder.url(for:))
    }

    /// Whether a turn without a project folder may offer `toolName`.
    static func worksWithoutProject(_ toolName: String) -> Bool {
        !projectOnlyToolNames.contains(toolName.lowercased())
    }

    /// The working-folder lines for a prompt whose turn has no project folder,
    /// or nil when no offered tool uses one. No path: the prompt stays the same
    /// for every chat, and relative paths are all the model needs.
    static func chatFolderPrompt(offering tools: [OpenAITool]) -> String? {
        guard tools.contains(where: {
            workspaceRootedToolNames.contains($0.function.name.lowercased())
        }) else { return nil }
        return "## Workspace Environment\nThis chat has no project. File and shell tools work in a private folder "
            + "that belongs to this chat and starts empty. Use relative paths. The user's own files are not in it."
    }
}
