import Foundation

/// Formatting utilities for hardware metrics, timing durations, generation rates, and byte sizes.
enum MetricFormat {
    /// Shown while there is no value yet.
    static let placeholder = "--"

    private static let memoryFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .memory
        return formatter
    }()

    private static let storageFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useMB, .useGB, .useTB]
        formatter.includesUnit = true
        formatter.isAdaptive = true
        return formatter
    }()

    /// Formats a time duration in seconds, displaying milliseconds for sub-second durations.
    static func seconds(_ value: Double?) -> String {
        guard let value else { return placeholder }
        if value < 1 { return String(format: "%.0f ms", value * 1000) }
        return String(format: "%.2f s", value)
    }

    /// Formats a time duration in milliseconds with one decimal place.
    static func milliseconds(_ value: Double?) -> String {
        guard let value else { return placeholder }
        return "\(value.formatted(.number.precision(.fractionLength(1)))) ms"
    }

    /// Formats a token throughput rate with one decimal place.
    static func rate(_ value: Double) -> String {
        String(format: "%.1f", value)
    }

    /// Formats a percentage value with one decimal place.
    static func percent(_ value: Double) -> String {
        String(format: "%.1f%%", value)
    }

    /// Formats memory byte count into a human-readable memory string.
    static func memory(_ bytes: UInt64?) -> String {
        guard let bytes else { return placeholder }
        return memoryFormatter.string(fromByteCount: Int64(bytes))
    }

    /// Formats disk storage byte count into a human-readable storage string.
    static func storage(_ bytes: UInt64) -> String {
        storageFormatter.string(fromByteCount: Int64(clamping: bytes))
    }

    static func transferBytes(_ bytesPerSecond: Double) -> String {
        let bytes: Int64
        if !bytesPerSecond.isFinite || bytesPerSecond <= 0 {
            bytes = 0
        } else if bytesPerSecond >= Double(Int64.max) {
            bytes = .max
        } else {
            bytes = Int64(bytesPerSecond)
        }
        return ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    /// Formats a single file's size, KB included.
    ///
    /// Separate from `storage` on purpose: that one is for MODEL installs and
    /// deliberately floors at MB, which reads a 27 KB document as "0 MB".
    static func fileSize(_ bytes: Int?) -> String? {
        guard let bytes, bytes > 0 else { return nil }
        return fileSizeFormatter.string(fromByteCount: Int64(clamping: bytes))
    }

    private static let fileSizeFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useKB, .useMB, .useGB]
        formatter.isAdaptive = true
        return formatter
    }()
}
