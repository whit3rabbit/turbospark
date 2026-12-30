import AppKit
import AVFoundation
import AudioToolbox
import CoreAudio
import CoreMedia
import Foundation
import ScreenCaptureKit

struct AudioCaptureTimeline {
    let start: Double
    private var pausedAt: Double?
    private var pausedDuration: Double = 0
    init(start: Double) { self.start = start }
    mutating func pause(at time: Double) { if pausedAt == nil { pausedAt = time } }
    mutating func resume(at time: Double) {
        if let pausedAt { pausedDuration += max(0, time - pausedAt); self.pausedAt = nil }
    }
    func elapsed(at time: Double) -> Double { max(0, (pausedAt ?? time) - start - pausedDuration) }
    func offset(at time: Double) -> Double? {
        guard pausedAt == nil, time.isFinite, time >= start else { return nil }
        return max(0, time - start - pausedDuration)
    }
}

final class AudioCaptureBudget: @unchecked Sendable {
    let limit: Int
    private let lock = NSLock()
    private var bytes = 0
    init(limit: Int) { self.limit = limit }
    var pendingBytes: Int { lock.lock(); defer { lock.unlock() }; return bytes }
    func reserve(_ count: Int) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard count >= 0, count <= limit - bytes else { return false }
        bytes += count
        return true
    }
    func release(_ count: Int) { lock.lock(); bytes = max(0, bytes - max(0, count)); lock.unlock() }
}

/// Capture owns no UI or model state. The sink must commit each chunk synchronously
/// and must never wait for MainActor, so profile lock can safely drain it.
final class AudioCapture: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    struct Microphone: Identifiable, Sendable { var id: UInt32; var name: String; var uid: String = "" }
    struct Application: Identifiable, Sendable { var id: Int32; var name: String }
    enum SystemSource: Equatable, Sendable { case none, all, application(Int32) }
    enum InputSource: String, CaseIterable, Sendable { case microphone, system }
    struct Configuration: Sendable {
        var microphoneID: UInt32? = nil
        var capturesMicrophone = true
        var systemSource: SystemSource = .none
        /// False for a voice call (OC-08): packets go only to the live feed,
        /// nothing is chunked, encoded or handed to `onChunk`, so a call
        /// writes no audio anywhere.
        var persistsChunks = true
    }
    enum Event: Sendable {
        case level(source: String, value: Float)
        case failure(String)
        case interruption(String)
    }
    enum CaptureError: LocalizedError {
        case permission, systemAudioPermission, unavailable, noSource, alreadyRecording, invalidFormat
        var errorDescription: String? {
            switch self {
            // Both point at the access sheet, which covers never asked and
            // turned off alike. System Settings alone cannot: macOS lists
            // TurboSpark there only after it has asked once.
            case .permission: return AppStrings.localized("Microphone access is not allowed. Open Check devices and permissions on the Record page to allow it.")
            case .systemAudioPermission: return AppStrings.localized("App or system audio access is not allowed. Open Check devices and permissions on the Record page to allow it.")
            case .unavailable: return AppStrings.localized("The selected audio source is unavailable. Select an available microphone or application.")
            case .noSource: return AppStrings.localized("Select a microphone or system audio source before recording.")
            case .alreadyRecording: return AppStrings.localized("A recording is already active. Stop it before starting another.")
            case .invalidFormat: return AppStrings.localized("The audio source has an unsupported format. Choose another input device.")
            }
        }
    }

    private struct SystemTap {
        var engine: AVAudioEngine
        var tapID: AudioObjectID
        var aggID: AudioObjectID
        var outputDevice: AudioObjectID
    }

    private let lock = NSLock()
    private let persistence = DispatchQueue(label: "app.turbospark.audio.capture.persistence", qos: .userInitiated)
    private let events = DispatchQueue(label: "app.turbospark.audio.capture.events")
    private let systemQueue = DispatchQueue(label: "app.turbospark.audio.capture.system", qos: .userInitiated)
    private let budget = AudioCaptureBudget(limit: 8 * 1024 * 1024)
    private let onChunk: @Sendable (AudioCaptureChunk) throws -> Void
    private let onEvent: @Sendable (Event) -> Void
    private var accepting = false
    private var starting = false
    private var generation: UInt64 = 0
    private var timeline: AudioCaptureTimeline?
    private var stoppedElapsed: Double = 0
    private var engine: AVAudioEngine?
    private var systemEngine: AVAudioEngine?
    private var systemTapID: AudioObjectID?
    private var systemAggregateID: AudioObjectID?
    private var systemTapMonitor: SystemAudioTapMonitor?
    private var stream: SCStream?
    private var configurationObserver: NSObjectProtocol?
    private var applicationObserver: NSObjectProtocol?
    private var terminalFailure: String?
    // Accessed only on the persistence queue.
    private var accumulators: [String: Chunker] = [:]
    private var writeFailed = false
    /// Live transcription's copy of each packet. Read under `lock` in
    /// `enqueue`, so nothing reaches it after `stopAcceptingAndDrain`.
    private var liveFeed: AudioLiveFeed?
    /// Whether packets are chunked and persisted. Read under `lock`.
    private var persistsChunks = true

    init(onChunk: @escaping @Sendable (AudioCaptureChunk) throws -> Void, onEvent: @escaping @Sendable (Event) -> Void) {
        self.onChunk = onChunk
        self.onEvent = onEvent
    }

    /// Capture checks access and never asks for it. The macOS prompts are
    /// shown only by `RecordingPermissions`, after the user chooses Allow in
    /// the recording access sheet (DESIGN.md, Asking for macOS access).
    static func microphoneAccessAllowed() -> Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }

    /// ScreenCaptureKit raises the screen recording prompt from any content
    /// query when access is missing, so every query is behind this check.
    static func systemAudioAccessAllowed() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    /// What to report when the ScreenCaptureKit fallback has no access. On
    /// 14.2 and later it is reached only because the tap failed, and asking
    /// for screen recording there would send the user to the wrong grant.
    private static var tapFallbackError: CaptureError {
        if #available(macOS 14.2, *) { return .unavailable }
        return .systemAudioPermission
    }

    static func applications() async throws -> [Application] {
        if #available(macOS 14.2, *) {
            let apps = NSWorkspace.shared.runningApplications
                .filter { $0.activationPolicy == .regular && $0.processIdentifier != ProcessInfo.processInfo.processIdentifier }
                .compactMap { app -> Application? in
                    guard let name = app.localizedName, !name.isEmpty else { return nil }
                    return Application(id: app.processIdentifier, name: name)
                }
                .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
            if !apps.isEmpty { return apps }
        }
        guard systemAudioAccessAllowed() else { throw CaptureError.systemAudioPermission }
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false)
        return content.applications.filter { $0.processID != ProcessInfo.processInfo.processIdentifier }.map { Application(id: $0.processID, name: $0.applicationName) }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func microphones() throws -> [Microphone] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else { throw CaptureError.unavailable }
        var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids) == noErr else { throw CaptureError.unavailable }
        return ids.compactMap { id in
            var streams = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioDevicePropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
            var bytes: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &streams, 0, nil, &bytes) == noErr, bytes > 0 else { return nil }
            var property = AudioObjectPropertyAddress(mSelector: kAudioObjectPropertyName, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            var name: Unmanaged<CFString>?
            bytes = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            guard AudioObjectGetPropertyData(id, &property, 0, nil, &bytes, &name) == noErr, let name else { return nil }
            // The UID is what settings store: the object id changes across
            // reboots and replugs. Reading HAL properties opens no input and
            // shows no prompt.
            var uidProperty = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceUID, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            var uid: Unmanaged<CFString>?
            bytes = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            let uidText = AudioObjectGetPropertyData(id, &uidProperty, 0, nil, &bytes, &uid) == noErr ? (uid?.takeUnretainedValue() as String?) ?? "" : ""
            return Microphone(id: id, name: name.takeUnretainedValue() as String, uid: uidText)
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    private func setPersistsChunks(_ value: Bool) {
        lock.lock()
        persistsChunks = value
        lock.unlock()
    }

    func start(configuration: Configuration) async throws {
        guard let generation = try reserveStart() else { throw CaptureError.alreadyRecording }
        setPersistsChunks(configuration.persistsChunks)
        var newStream: SCStream?
        var newSysTap: SystemTap? = nil
        do {
            guard configuration.capturesMicrophone || configuration.systemSource != .none else { throw CaptureError.noSource }
            if configuration.systemSource != .none {
                // First try native macOS CoreAudio Process Tap (requires no Screen Recording permission)
                if #available(macOS 14.2, *), let tap = try? makeSystemAudioTap(source: configuration.systemSource) {
                    newSysTap = tap
                } else {
                    guard Self.systemAudioAccessAllowed() else { throw Self.tapFallbackError }
                    let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: false)
                    guard let display = content.displays.first else { throw CaptureError.unavailable }
                    let filter: SCContentFilter
                    switch configuration.systemSource {
                    case .none: throw CaptureError.noSource
                    case .all:
                        filter = SCContentFilter(display: display, excludingApplications: content.applications.filter { $0.processID == ProcessInfo.processInfo.processIdentifier }, exceptingWindows: [])
                    case .application(let pid):
                        guard pid != ProcessInfo.processInfo.processIdentifier, let application = content.applications.first(where: { $0.processID == pid }) else { throw CaptureError.unavailable }
                        filter = SCContentFilter(display: display, including: [application], exceptingWindows: [])
                    }
                    let config = SCStreamConfiguration()
                    config.capturesAudio = true
                    config.excludesCurrentProcessAudio = true
                    config.sampleRate = 48_000
                    config.channelCount = 2
                    config.width = 2
                    config.height = 2
                    config.minimumFrameInterval = CMTime(value: 1, timescale: 1)
                    config.showsCursor = false
                    let stream = SCStream(filter: filter, configuration: config, delegate: self)
                    try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: systemQueue)
                    newStream = stream
                }
            }
            let newEngine = configuration.capturesMicrophone ? try makeMicrophoneEngine(device: configuration.microphoneID) : nil
            persistence.sync { accumulators.removeAll(); writeFailed = false }
            guard activate(engine: newEngine, systemTap: newSysTap, stream: newStream, generation: generation, source: configuration.systemSource) else {
                newEngine?.inputNode.removeTap(onBus: 0)
                newEngine?.stop()
                if let newSysTap {
                    newSysTap.engine.inputNode.removeTap(onBus: 0)
                    newSysTap.engine.stop()
                    AudioHardwareDestroyAggregateDevice(newSysTap.aggID)
                    if #available(macOS 14.2, *) {
                        AudioHardwareDestroyProcessTap(newSysTap.tapID)
                    }
                }
                throw CancellationError()
            }
            try newEngine?.start()
            try newSysTap?.engine.start()
            if let newStream { try await newStream.startCapture() }
            guard isAccepting else { throw CancellationError() }
        } catch {
            _ = stopAcceptingAndDrain(expectedGeneration: generation)
            if let newStream {
                try? await newStream.stopCapture()
                clearStream(newStream)
            }
            if let newSysTap {
                newSysTap.engine.inputNode.removeTap(onBus: 0)
                newSysTap.engine.stop()
                AudioHardwareDestroyAggregateDevice(newSysTap.aggID)
                if #available(macOS 14.2, *) {
                    AudioHardwareDestroyProcessTap(newSysTap.tapID)
                }
            }
            throw error
        }
    }

    var failureMessage: String? { lock.lock(); defer { lock.unlock() }; return terminalFailure }

    func currentElapsed() -> Double {
        lock.lock(); defer { lock.unlock() }
        return timeline?.elapsed(at: Self.now) ?? stoppedElapsed
    }

    func pause() {
        lock.lock()
        if accepting { timeline?.pause(at: Self.now) }
        lock.unlock()
        persistence.async { [self] in flushAll() }
    }

    func resume() {
        lock.lock(); if accepting { timeline?.resume(at: Self.now) }; lock.unlock()
    }

    /// This is the profile lifecycle barrier. No sink call is possible after it
    /// returns. ScreenCaptureKit's asynchronous shutdown can finish afterward.
    @discardableResult func stopAcceptingAndDrain() -> Double {
        stopAcceptingAndDrain(expectedGeneration: nil) ?? 0
    }

    private func stopAcceptingAndDrain(expectedGeneration: UInt64?) -> Double? {
        lock.lock()
        if let expectedGeneration, generation != expectedGeneration { lock.unlock(); return nil }
        accepting = false
        starting = false
        generation &+= 1
        stoppedElapsed = timeline?.elapsed(at: Self.now) ?? stoppedElapsed
        timeline = nil
        let engine = self.engine
        self.engine = nil
        let sysEngine = self.systemEngine
        self.systemEngine = nil
        let tapID = self.systemTapID
        self.systemTapID = nil
        let aggID = self.systemAggregateID
        self.systemAggregateID = nil
        let tapMonitor = self.systemTapMonitor
        self.systemTapMonitor = nil
        let observer = configurationObserver
        configurationObserver = nil
        let applicationObserver = self.applicationObserver
        self.applicationObserver = nil
        lock.unlock()
        tapMonitor?.cancel()
        if let observer { NotificationCenter.default.removeObserver(observer) }
        if let applicationObserver { NSWorkspace.shared.notificationCenter.removeObserver(applicationObserver) }
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        sysEngine?.inputNode.removeTap(onBus: 0)
        sysEngine?.stop()
        if let aggID { AudioHardwareDestroyAggregateDevice(aggID) }
        if let tapID {
            if #available(macOS 14.2, *) {
                AudioHardwareDestroyProcessTap(tapID)
            }
        }
        persistence.sync { flushAll() }
        return stoppedElapsed
    }

    @discardableResult func stop() async -> Double {
        let duration = stopAcceptingAndDrain()
        if let stream = takeStream() { try? await stream.stopCapture() }
        return duration
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fail(error.localizedDescription, interruption: true)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio, sampleBuffer.isValid, CMSampleBufferDataIsReady(sampleBuffer),
              let description = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(description),
              let format = AVAudioFormat(streamDescription: asbd) else { return }
        let frames = CMSampleBufferGetNumSamples(sampleBuffer)
        guard format.sampleRate.isFinite, (8_000...192_000).contains(format.sampleRate),
              frames > 0, frames <= Int(format.sampleRate * 5), (1...8).contains(format.channelCount),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)) else { fail(AppStrings.localized("System audio returned an invalid buffer. Stop and select the source again.")); return }
        buffer.frameLength = AVAudioFrameCount(frames)
        let result = CMSampleBufferCopyPCMDataIntoAudioBufferList(sampleBuffer, at: 0, frameCount: Int32(frames), into: buffer.mutableAudioBufferList)
        guard result == noErr else { fail(AppStrings.localized("System audio could not be read. Stop and select the source again.")); return }
        let hostTime = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        enqueue(buffer, hostTime: hostTime, source: "system")
    }

    private static var now: Double { AVAudioTime.seconds(forHostTime: mach_absolute_time()) }
    private var isAccepting: Bool { lock.lock(); defer { lock.unlock() }; return accepting }
    private func reserveStart() throws -> UInt64? {
        lock.lock(); defer { lock.unlock() }
        // A cancelled starter must not mint a fresh generation after teardown.
        guard !Task.isCancelled else { throw CancellationError() }
        guard !starting, !accepting, stream == nil else { return nil }
        starting = true
        generation &+= 1
        return generation
    }
    private func activate(engine: AVAudioEngine?, systemTap: SystemTap?, stream: SCStream?, generation: UInt64, source: SystemSource) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard starting, self.generation == generation else { return false }
        self.engine = engine
        self.systemEngine = systemTap?.engine
        self.systemTapID = systemTap?.tapID
        self.systemAggregateID = systemTap?.aggID
        self.stream = stream
        timeline = AudioCaptureTimeline(start: Self.now)
        stoppedElapsed = 0
        terminalFailure = nil
        accepting = true
        starting = false
        if let engine {
            configurationObserver = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
                self?.fail(AppStrings.localized("The microphone configuration changed. Saved audio is safe. Select the input again and start a new recording."), interruption: true)
            }
        }
        if let systemTap {
            systemTapMonitor = SystemAudioTapMonitor(
                engine: systemTap.engine, outputDevice: systemTap.outputDevice
            ) { [weak self] in
                self?.fail(AppStrings.localized("The sound output changed and system audio stopped. Saved audio is safe. Start a new recording."), interruption: true)
            }
        }
        if case .application(let pid) = source {
            applicationObserver = NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didTerminateApplicationNotification, object: nil, queue: nil) { [weak self] notification in
                guard let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                      app.processIdentifier == pid else { return }
                self?.fail(AppStrings.localized("The recorded application closed. Saved audio is safe. Select an available source and start a new recording."), interruption: true)
            }
        }
        return true
    }
    private func clearStream(_ candidate: SCStream) {
        lock.lock(); defer { lock.unlock() }
        if stream === candidate { stream = nil }
    }
    private func takeStream() -> SCStream? { lock.lock(); defer { lock.unlock() }; let result = stream; stream = nil; return result }

    /// Also hands each captured packet to `feed` for live transcription.
    /// Set it before `start`.
    func attachLiveFeed(_ feed: AudioLiveFeed?) {
        lock.lock(); liveFeed = feed; lock.unlock()
    }

    private func makeMicrophoneEngine(device: UInt32?) throws -> AVAudioEngine {
        guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else { throw CaptureError.permission }
        let engine = AVAudioEngine()
        let input = engine.inputNode
        if var device {
            guard let unit = input.audioUnit,
                  AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &device, UInt32(MemoryLayout<UInt32>.size)) == noErr else { throw CaptureError.unavailable }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0, format.channelCount <= 8,
              format.commonFormat == .pcmFormatFloat32 else { throw CaptureError.invalidFormat }
        input.installTap(onBus: 0, bufferSize: 4096, format: format) { [weak self] buffer, time in
            guard time.isHostTimeValid else { self?.fail(AppStrings.localized("Microphone timestamps are unavailable. Choose another input device.")); return }
            self?.enqueue(buffer, hostTime: AVAudioTime.seconds(forHostTime: time.hostTime), source: "microphone")
        }
        engine.prepare()
        return engine
    }

    @available(macOS 14.2, *)
    private func makeSystemAudioTap(source: SystemSource) throws -> SystemTap {
        func halProcesses() -> [(id: AudioObjectID, pid: pid_t)] {
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyProcessObjectList,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var size: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else { return [] }
            let count = Int(size) / MemoryLayout<AudioObjectID>.size
            var ids = [AudioObjectID](repeating: 0, count: count)
            guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids) == noErr else { return [] }
            return ids.compactMap { id in
                var pidAddress = AudioObjectPropertyAddress(
                    mSelector: kAudioProcessPropertyPID,
                    mScope: kAudioObjectPropertyScopeGlobal,
                    mElement: kAudioObjectPropertyElementMain
                )
                var currentPID: pid_t = 0
                var pidSize = UInt32(MemoryLayout<pid_t>.size)
                guard AudioObjectGetPropertyData(id, &pidAddress, 0, nil, &pidSize, &currentPID) == noErr else { return nil }
                return (id, currentPID)
            }
        }

        func defaultOutputDevice() -> (id: AudioObjectID, uid: String)? {
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var deviceID = AudioObjectID(kAudioObjectUnknown)
            var size = UInt32(MemoryLayout<AudioObjectID>.size)
            guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID) == noErr else { return nil }
            var uidAddress = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyDeviceUID,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var uid: Unmanaged<CFString>?
            size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            guard AudioObjectGetPropertyData(deviceID, &uidAddress, 0, nil, &size, &uid) == noErr, let uid else { return nil }
            return (deviceID, uid.takeUnretainedValue() as String)
        }

        guard let (outputDevice, outputUID) = defaultOutputDevice() else { throw CaptureError.unavailable }

        let desc: CATapDescription
        switch source {
        case .none:
            throw CaptureError.noSource
        case .all:
            let myPID = ProcessInfo.processInfo.processIdentifier
            let exclude = halProcesses().filter { $0.pid == myPID }.map(\.id)
            desc = CATapDescription(stereoGlobalTapButExcludeProcesses: exclude)
        case .application(let pid):
            let targets = ApplicationAudioProcesses.matching(
                pid: pid,
                bundlePath: NSRunningApplication(processIdentifier: pid)?.bundleURL?.path,
                in: halProcesses().map {
                    .init(id: $0.id, pid: $0.pid, executablePath: ApplicationAudioProcesses.executablePath(of: $0.pid))
                }).map(\.id)
            guard !targets.isEmpty else { throw CaptureError.unavailable }
            desc = CATapDescription(stereoMixdownOfProcesses: targets)
        }

        var tapID = AudioObjectID(kAudioObjectUnknown)
        let sTap = AudioHardwareCreateProcessTap(desc, &tapID)
        guard sTap == noErr else { throw CaptureError.unavailable }

        let dict: [String: Any] = [
            kAudioAggregateDeviceNameKey: "TurboSparkSystemTap",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [[kAudioSubTapUIDKey: desc.uuid.uuidString, kAudioSubTapDriftCompensationKey: true]]
        ]
        var aggID = AudioObjectID(kAudioObjectUnknown)
        let sAgg = AudioHardwareCreateAggregateDevice(dict as CFDictionary, &aggID)
        guard sAgg == noErr else {
            AudioHardwareDestroyProcessTap(tapID)
            throw CaptureError.unavailable
        }

        let sysEngine = AVAudioEngine()
        let input = sysEngine.inputNode
        var dev = aggID
        let sDev = AudioUnitSetProperty(input.audioUnit!, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, UInt32(MemoryLayout<AudioObjectID>.size))
        let format = input.outputFormat(forBus: 0)
        guard sDev == noErr, format.sampleRate > 0, format.channelCount > 0, format.channelCount <= 8,
              format.commonFormat == .pcmFormatFloat32 else {
            AudioHardwareDestroyAggregateDevice(aggID)
            AudioHardwareDestroyProcessTap(tapID)
            throw CaptureError.invalidFormat
        }

        input.installTap(onBus: 0, bufferSize: 4096, format: format) { [weak self] buffer, time in
            guard time.isHostTimeValid else { return }
            self?.enqueue(buffer, hostTime: AVAudioTime.seconds(forHostTime: time.hostTime), source: "system")
        }
        sysEngine.prepare()
        return SystemTap(engine: sysEngine, tapID: tapID, aggID: aggID, outputDevice: outputDevice)
    }

    private func enqueue(_ buffer: AVAudioPCMBuffer, hostTime: Double, source: String) {
        lock.lock()
        guard accepting, let offset = timeline?.offset(at: hostTime) else { lock.unlock(); return }
        let bytes = Int(buffer.frameLength) * Int(buffer.format.channelCount) * MemoryLayout<Float>.size
        guard !persistsChunks || budget.reserve(bytes) else {
            lock.unlock()
            fail(AppStrings.localized("Recording stopped because storage could not keep up. Saved chunks are safe. Free disk space or choose a faster storage volume."))
            return
        }
        // Queue insertion and acceptance shutdown share this lock. Otherwise a
        // callback could enqueue plaintext after the profile drain returned.
        do {
            let samples = try AudioMediaIO.interleavedSamples(buffer)
            let rate = buffer.format.sampleRate
            let channels = Int(buffer.format.channelCount)
            // Never blocks: the feed drops a packet when live text falls behind.
            liveFeed?.offer(samples, sampleRate: rate, channels: channels, offset: offset, source: source)
            if !persistsChunks {
                // A call keeps no audio: the feed has the only copy.
                lock.unlock()
                return
            }
            persistence.async { [self] in
                defer { budget.release(bytes) }
                guard !writeFailed else { return }
                do {
                    let accumulator = accumulators[source] ?? Chunker(source: source)
                    accumulators[source] = accumulator
                    try accumulator.append(samples, sampleRate: rate, channels: channels, offset: offset, emit: onChunk)
                    let level = samples.isEmpty ? 0 : sqrt(samples.reduce(Float(0)) { $0 + $1 * $1 } / Float(samples.count))
                    emit(.level(source: source, value: min(1, level)))
                } catch { writeFailed = true; fail(error.localizedDescription, reportWhenStopped: true) }
            }
            lock.unlock()
        } catch { if persistsChunks { budget.release(bytes) }; lock.unlock(); fail(error.localizedDescription) }
    }

    private func emit(_ event: Event) {
        let localized: Event
        switch event {
        case .level: localized = event
        case .failure(let message): localized = .failure(Bundle.module.localizedString(forKey: message, value: message, table: nil))
        case .interruption(let message): localized = .interruption(Bundle.module.localizedString(forKey: message, value: message, table: nil))
        }
        events.async { [onEvent] in onEvent(localized) }
    }
    private func fail(_ message: String, interruption: Bool = false, reportWhenStopped: Bool = false) {
        lock.lock()
        let wasAccepting = accepting
        if wasAccepting || reportWhenStopped { terminalFailure = Bundle.module.localizedString(forKey: message, value: message, table: nil) }
        accepting = false
        timeline?.pause(at: Self.now)
        lock.unlock()
        if wasAccepting || reportWhenStopped { emit(interruption ? .interruption(message) : .failure(message)) }
    }
    private func flushAll() {
        guard !writeFailed else { return }
        do { for accumulator in accumulators.values { try accumulator.flush(emit: onChunk) } }
        catch { writeFailed = true; fail(error.localizedDescription, reportWhenStopped: true) }
    }

    final class Chunker {
        let source: String
        var samples: [Float] = []
        var sampleRate: Double = 0
        var channels = 0
        var offset: Double = 0
        var lastEnd: Double = 0
        init(source: String) { self.source = source }
        func append(_ packet: [Float], sampleRate: Double, channels: Int, offset: Double, emit: (AudioCaptureChunk) throws -> Void) throws {
            guard sampleRate.isFinite, (8_000...192_000).contains(sampleRate), channels > 0, channels <= 8,
                  packet.count % channels == 0, packet.allSatisfy(\.isFinite) else { throw CaptureError.invalidFormat }
            let expected = self.offset + (self.sampleRate > 0 ? Double(samples.count / max(1, self.channels)) / self.sampleRate : 0)
            if self.sampleRate != sampleRate || self.channels != channels || (!samples.isEmpty && abs(offset - expected) > 0.05) { try flush(emit: emit) }
            self.sampleRate = sampleRate
            self.channels = channels
            var cursor = 0
            if samples.isEmpty {
                // Late packets after a clock discontinuity cannot overlap audio
                // that has already been committed for this source.
                let overlap = max(0, lastEnd - offset)
                cursor = min(packet.count, Int((overlap * sampleRate).rounded(.up)) * channels)
                self.offset = max(offset, lastEnd)
            }
            let capacity = Int(sampleRate * 5) * channels
            while cursor < packet.count {
                let amount = min(capacity - samples.count, packet.count - cursor)
                samples.append(contentsOf: packet[cursor..<(cursor + amount)])
                cursor += amount
                if samples.count == capacity { try flush(emit: emit) }
            }
        }
        func flush(emit: (AudioCaptureChunk) throws -> Void) throws {
            guard !samples.isEmpty else { return }
            let count = Int64(samples.count / channels)
            let chunk = AudioCaptureChunk(wav: try AudioMediaIO.wav(samples: samples, sampleRate: sampleRate, channels: channels), sampleRate: sampleRate, channels: channels, frameCount: count, offset: offset, source: source)
            try emit(chunk)
            lastEnd = offset + Double(count) / sampleRate
            offset = lastEnd
            samples.removeAll(keepingCapacity: true)
        }
    }
}
