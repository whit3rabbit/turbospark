import AVFoundation
import CoreAudio
import Darwin
import Foundation

/// Reports, once, that a system audio tap can no longer deliver audio: its
/// engine stopped after a configuration change, or the output device that
/// clocks it is gone. Without this the recording goes on with silence.
///
/// A change of default output alone is not reported. The tap follows the
/// recorded processes, so it can keep working while the old device exists.
final class SystemAudioTapMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "app.turbospark.audio.capture.tap-monitor")
    private var onLost: (@Sendable () -> Void)?
    private var observer: NSObjectProtocol?
    private var deviceListener: AudioObjectPropertyListenerBlock?
    private let outputDevice: AudioObjectID
    private static let aliveAddress = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyDeviceIsAlive,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)

    init(
        engine: AVAudioEngine, outputDevice: AudioObjectID,
        isRunning: @escaping @Sendable (AVAudioEngine) -> Bool = { $0.isRunning },
        onLost: @escaping @Sendable () -> Void
    ) {
        self.outputDevice = outputDevice
        self.onLost = onLost
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self, weak engine] _ in
            // AVAudioEngine posts this from its own queue and must not be
            // called back into, or released, from there.
            self?.queue.async {
                guard let engine, !isRunning(engine) else { return }
                self?.report()
            }
        }
        guard outputDevice != kAudioObjectUnknown else { return }
        let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, !Self.isAlive(self.outputDevice) else { return }
            self.report()
        }
        var address = Self.aliveAddress
        if AudioObjectAddPropertyListenerBlock(outputDevice, &address, queue, listener) == noErr {
            deviceListener = listener
        }
    }

    deinit { cancel() }

    func cancel() {
        lock.lock()
        onLost = nil
        let observer = self.observer
        self.observer = nil
        let listener = deviceListener
        deviceListener = nil
        lock.unlock()
        if let observer { NotificationCenter.default.removeObserver(observer) }
        if let listener {
            var address = Self.aliveAddress
            AudioObjectRemovePropertyListenerBlock(outputDevice, &address, queue, listener)
        }
    }

    private func report() {
        lock.lock()
        let callback = onLost
        onLost = nil
        lock.unlock()
        callback?()
    }

    private static func isAlive(_ device: AudioObjectID) -> Bool {
        var address = aliveAddress
        var alive: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        // An error means the device object no longer exists.
        return AudioObjectGetPropertyData(device, &address, 0, nil, &size, &alive) == noErr && alive != 0
    }
}

/// Which CoreAudio processes make up one application.
enum ApplicationAudioProcesses {
    struct Process: Equatable {
        var id: AudioObjectID
        var pid: pid_t
        var executablePath: String?
    }

    /// The app's own process plus every process whose executable is inside
    /// its bundle. Browsers and Electron apps play sound from such a helper.
    /// Nothing outside the bundle is added, so Safari's shared WebKit
    /// processes are not found: only private API ties them to Safari.
    static func matching(pid: pid_t, bundlePath: String?, in processes: [Process]) -> [Process] {
        let prefix = bundlePath.map { canonical($0) + "/" }
        return processes.filter { process in
            if process.pid == pid { return true }
            guard let prefix, let path = process.executablePath else { return false }
            return canonical(path).hasPrefix(prefix)
        }
    }

    static func executablePath(of pid: pid_t) -> String? {
        var buffer = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        guard proc_pidpath(pid, &buffer, UInt32(buffer.count)) > 0 else { return nil }
        return String(cString: buffer)
    }

    private static func canonical(_ path: String) -> String {
        URL(fileURLWithPath: path).resolvingSymlinksInPath().path
    }
}
