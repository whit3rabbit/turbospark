import Foundation
import TurboSpark

/// `AppModel`'s own nested vocabulary: the phase a turn is in, the section
/// the window is showing, and the mode the app is being used in.
///
/// Split out of the base file, which the package's own convention says is
/// for published state and core lifecycle (`swift/CLAUDE.md`) -- three enum
/// declarations with their display tables are neither, and they are the part
/// of that file most likely to be read on its own. Still NESTED, so every
/// `AppModel.AppNavigationSection` spelling in the views and the tests is
/// unchanged.
extension AppModel {
    /// The current execution phase of text generation.
    public enum GenerationPhase: Equatable, Sendable {
        /// No active generation.
        case idle
        /// Evaluating prompt tokens into key-value cache.
        case prefill
        /// Generating new output tokens sequentially or speculatively.
        case decode
    }

    /// Primary top-level navigation destination in the application.
    public enum AppNavigationSection: String, CaseIterable, Identifiable, Sendable {
        case chat
        case images
        case files
        case modelManager
        case modelHub
        case server
        case audio
        case humanize

        public var id: String { rawValue }
        public var title: String {
            switch self {
            case .chat: return "Chat"
            case .images: return "Image Generation"
            case .files: return "Files"
            case .modelManager: return "Models"
            case .modelHub: return "Discover"
            case .server: return "API"
            case .audio: return "Audio"
            case .humanize: return "Humanize"
            }
        }
        public var systemImage: String {
            switch self {
            case .chat: return "bubble.left.and.bubble.right"
            case .images: return "photo.on.rectangle"
            case .files: return "folder"
            case .modelManager: return "internaldrive"
            case .modelHub: return "shippingbox"
            case .server: return "server.rack"
            case .audio: return "waveform"
            case .humanize: return "text.badge.checkmark"
            }
        }
        /// Filled variant used when the section is the active one.
        public var selectedSystemImage: String {
            switch self {
            case .chat: return "bubble.left.and.bubble.right.fill"
            case .images: return "photo.on.rectangle.angled"
            case .files: return "folder.fill"
            case .modelManager: return "internaldrive.fill"
            case .modelHub: return "shippingbox.fill"
            case .server: return "server.rack"
            case .audio: return "waveform"
            case .humanize: return "text.badge.checkmark"
            }
        }
        /// Full-bleed sections that replace the chat window, so the chat's
        /// artifact, output and browser panes stay hidden while one is active.
        public var hidesChatPanes: Bool {
            switch self {
            case .images, .audio, .humanize: return true
            case .chat, .files, .modelManager, .modelHub, .server: return false
            }
        }
        /// Sections with content of their own in the sidebar (the chat list,
        /// which Humanize shares, the Audio pages, and the Images, Models and
        /// API modes).
        public var hasSidebarPanel: Bool {
            switch self {
            case .chat, .humanize, .audio, .images, .modelManager, .modelHub, .server: return true
            case .files: return false
            }
        }
        /// The sidebar row this section lights up. Discover is a mode of Models
        /// (reached from its panel), not a row of its own, so it highlights the
        /// Models row and the rail's Models icon.
        public var navigationRow: AppNavigationSection {
            self == .modelHub ? .modelManager : self
        }
        /// The sidebar selector's segment for this section, or nil for a tool
        /// that belongs to no mode. Humanize is one of Chat's pages.
        public var sidebarMode: AppNavigationSection? {
            switch self {
            case .chat, .humanize: return .chat
            case .images: return .images
            case .audio: return .audio
            case .files, .modelManager, .modelHub, .server: return nil
            }
        }
        /// The selector's one-word name: "Image Generation" does not fit a third
        /// of the sidebar.
        public var modeTitle: String { self == .images ? "Image" : title }
        /// Whether the Generation menu's Generate/Queue item may run the chat
        /// draft. Only the chat section shows the composer it would send: a
        /// menu item enabled anywhere else ran a draft the user could not see,
        /// and in Images, Audio and Humanize it took Cmd+Return away from the
        /// workspace's own (disabled) run button.
        public var runsChatGenerationCommand: Bool { self == .chat }

        /// Sections whose own run and stop controls bind Cmd+Return and Cmd+.,
        /// so the chat-scoped Generation menu items must stand down there or
        /// they cancel the chat while the user is stopping the visible job.
        public var ownsGenerationShortcuts: Bool {
            switch self {
            case .images, .audio, .humanize: return true
            case .chat, .files, .modelManager, .modelHub, .server: return false
            }
        }
        /// Keyboard shortcut character shown in the rail tooltip.
        public var shortcutKey: Character {
            switch self {
            case .chat: return "1"
            case .images: return "2"
            case .files: return "3"
            case .modelManager: return "4"
            case .modelHub: return "5"
            case .server: return "6"
            case .audio: return "7"
            case .humanize: return "8"
            }
        }
    }

    /// Primary user interface interaction mode.
    public enum AppInteractionMode: String, Codable, CaseIterable, Identifiable, Sendable {
        case chat
        case projects

        public var id: String { rawValue }
        public var title: String {
            switch self {
            case .chat: return "Chat"
            case .projects: return "Projects"
            }
        }
        public var systemImage: String {
            switch self {
            case .chat: return "bubble.left.and.bubble.right"
            case .projects: return "chevron.left.forwardslash.chevron.right"
            }
        }
    }
}
