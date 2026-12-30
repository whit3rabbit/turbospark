import Foundation

/// Whether the helper may post input, and whether an Escape press stops it.
/// Kept apart from the helper so its ordering rules can be tested.
public struct ComputerUseStopGate: Sendable {
    /// Escape counts only this long after the agent acted, so the user's
    /// ordinary Escape presses do not stop it.
    public static let escapeWindow: TimeInterval = 10

    public private(set) var isStopped = false
    private var lastActivity: Date = .distantPast

    public init() {}

    public mutating func stop() { isStopped = true }
    public mutating func resume() { isStopped = false }

    /// Call before every step that leads to input, and again after every
    /// suspension point: Stop can arrive while the helper waits for the
    /// target app to come to the front. Returns false when input must not be
    /// posted.
    public mutating func mayPostInput(at now: Date = Date()) -> Bool {
        guard !isStopped else { return false }
        lastActivity = now
        return true
    }

    public func escapeStops(at now: Date = Date()) -> Bool {
        now.timeIntervalSince(lastActivity) < Self.escapeWindow
    }
}
