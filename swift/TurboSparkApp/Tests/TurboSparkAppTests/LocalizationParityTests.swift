import XCTest
@testable import TurboSparkApp

/// Parity and hygiene gates over the string catalog -- the part of the
/// lmstudio-ai/localization model worth copying (automated validation of
/// every language's keys) expressed against the xcstrings catalog this
/// package actually builds from. `LocalizationTests` proves the compile
/// chain runs; these tests prove the catalog's CONTENT stays complete,
/// well-formed, and reachable from the call sites.
///
/// All of them parse `Localization/Localizable.xcstrings` directly through
/// `#filePath` (same reasoning as `LocalizationTests.sourceCatalogURL`): the
/// source catalog is the thing translators edit, and a stale compiled output
/// must not be able to green a content check.
final class LocalizationParityTests: XCTestCase {
    private var sourceCatalogURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // Tests/TurboSparkAppTests/
            .deletingLastPathComponent()   // Tests/
            .deletingLastPathComponent()   // TurboSparkApp/
            .appendingPathComponent("Localization/Localizable.xcstrings")
    }

    private var sourcesRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/TurboSparkApp")
    }

    /// Every language the in-app picker offers, as BCP-47 raw values.
    /// Compared case-insensitively against the catalog: the catalog stores
    /// `pt-BR`, the compiled output lowercases to `pt-br`, and neither
    /// spelling is a promise the other side can rely on.
    private var offeredLanguages: [String] {
        AppLanguage.allCases.filter { $0 != .system }.map { $0.rawValue }
    }

    private func loadCatalogStrings() throws -> [String: Any] {
        let data = try Data(contentsOf: sourceCatalogURL)
        let json = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: data) as? [String: Any])
        return try XCTUnwrap(json["strings"] as? [String: Any])
    }

    /// Every (state, value) pair reachable under one localization entry:
    /// a plain entry carries a `stringUnit`, a plural entry nests several
    /// under `variations`. Walks generically so a future `substitutions`
    /// block is covered without a format change here.
    private func stringUnits(_ node: Any) -> [(state: String, value: String)] {
        var out: [(state: String, value: String)] = []
        if let dict = node as? [String: Any] {
            if let unit = dict["stringUnit"] as? [String: Any] {
                out.append((unit["state"] as? String ?? "",
                            unit["value"] as? String ?? ""))
            }
            for (_, child) in dict where child is [String: Any] || child is [Any] {
                out.append(contentsOf: stringUnits(child))
            }
        } else if let array = node as? [Any] {
            for child in array {
                out.append(contentsOf: stringUnits(child))
            }
        }
        return out
    }

    private func localizationEntry(
        _ localizations: [String: Any], language: String
    ) -> [String: Any]? {
        let lowered = Dictionary(
            uniqueKeysWithValues: localizations.map { ($0.key.lowercased(), $0.value) })
        return lowered[language.lowercased()] as? [String: Any]
    }

    // MARK: - Format specifiers

    /// printf-style specifiers, positional forms included, length modifiers
    /// consumed so `%lld` is one specifier rather than `%` + a stray `l`.
    private static let specifierPattern =
        "%(?:\\d+\\$)?(?:ll|hh|l|h)?[@dDuUxXoOfeEgGcCsSp]"

    private func specifiers(in text: String) -> [String] {
        let stripped = text.replacingOccurrences(of: "%%", with: "")
        guard let regex = try? NSRegularExpression(pattern: Self.specifierPattern) else {
            return []
        }
        let range = NSRange(stripped.startIndex..., in: stripped)
        return regex.matches(in: stripped, range: range).compactMap {
            Range($0.range, in: stripped).map { String(stripped[$0]) }
        }.sorted()
    }

    /// True when `candidate` adds no specifier `english` lacks -- the crash
    /// direction is a translation carrying a placeholder the call site never
    /// supplies an argument for. Omission is checked separately per key kind.
    private func specifiers(_ candidate: [String], fitIn english: [String]) -> Bool {
        var available = english
        for specifier in candidate {
            guard let index = available.firstIndex(of: specifier) else { return false }
            available.remove(at: index)
        }
        return true
    }

    // MARK: 1. Full key x language parity

    func testEveryCatalogKeyIsTranslatedInEveryOfferedLanguage() throws {
        let strings = try loadCatalogStrings()
        var problems: [String] = []
        for (key, entry) in strings {
            let localizations = try XCTUnwrap(
                (entry as? [String: Any])?["localizations"] as? [String: Any],
                "key \(key) has no localizations block")
            for language in offeredLanguages {
                guard let loc = localizationEntry(localizations, language: language) else {
                    problems.append("\(key): missing \(language)")
                    continue
                }
                let units = stringUnits(loc)
                if units.isEmpty {
                    problems.append("\(key): \(language) has no string units")
                }
                for unit in units where unit.state != "translated" || unit.value.isEmpty {
                    problems.append(
                        "\(key): \(language) unit state=\(unit.state) value=\(unit.value)")
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "incomplete translations (every offered language needs a translated, "
                + "non-empty value for every key):\n" + problems.joined(separator: "\n"))
    }

    // MARK: 2. Format-specifier parity

    func testEveryTranslationCarriesNoUnknownFormatSpecifier() throws {
        let strings = try loadCatalogStrings()
        var problems: [String] = []
        for (key, entry) in strings {
            guard let localizations =
                (entry as? [String: Any])?["localizations"] as? [String: Any],
                let english = localizationEntry(localizations, language: "en")
            else { continue }
            let englishValues = stringUnits(english).map { specifiers(in: $0.value) }
            let isPlural = (english["variations"] as? [String: Any])?["plural"] != nil
            for language in offeredLanguages {
                guard let loc = localizationEntry(localizations, language: language)
                else { continue }
                for unit in stringUnits(loc) {
                    let got = specifiers(in: unit.value)
                    if isPlural {
                        // Plural categories may legitimately OMIT the count
                        // (Arabic zero/one/two and Hebrew one spell the word
                        // out), but must never invent one.
                        if !englishValues.contains(where: { specifiers(got, fitIn: $0) }) {
                            problems.append("\(key) [\(language)]: \(unit.value) -> \(got)")
                        }
                    } else if got != englishValues.first {
                        problems.append("\(key) [\(language)]: \(unit.value) -> \(got)")
                    }
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "format-specifier mismatches against English:\n"
                + problems.joined(separator: "\n"))
    }

    // MARK: 3. Plural structure

    func testPluralKeysUsePluralVariationsInEveryLanguage() throws {
        let strings = try loadCatalogStrings()
        var problems: [String] = []
        var pluralKeyCount = 0
        for (key, entry) in strings {
            guard let localizations =
                (entry as? [String: Any])?["localizations"] as? [String: Any]
            else { continue }
            let englishVariations =
                (localizations["en"] as? [String: Any])?["variations"] as? [String: Any]
            guard let englishPlural = englishVariations?["plural"] as? [String: Any] else {
                continue
            }
            pluralKeyCount += 1
            XCTAssertFalse(
                englishPlural.isEmpty,
                "\(key): English plural block has no categories")
            for language in offeredLanguages {
                guard let loc = localizationEntry(localizations, language: language)
                else { continue }
                let variations = loc["variations"] as? [String: Any]
                let plural = variations?["plural"] as? [String: Any]
                if plural == nil || plural?.isEmpty == true {
                    problems.append("\(key): \(language) lacks plural variations")
                }
            }
        }
        XCTAssertGreaterThan(
            pluralKeyCount, 0,
            "no plural key found; the fixture this test guards has vanished")
        XCTAssertTrue(
            problems.isEmpty,
            "plural keys must carry plural variations in every language:\n"
                + problems.joined(separator: "\n"))
    }

    // MARK: 4. Key hygiene

    /// ASCII `...` and the ellipsis character are the same UI intent; two
    /// keys differing only there split the translation work in two (this
    /// repo once carried `Add Folder...` beside `Add Folder…`). Case is
    /// deliberately NOT normalized: sentence-case and title-case English
    /// copies are different surfaces.
    func testKeysDoNotCollideAfterEllipsisNormalization() throws {
        let strings = try loadCatalogStrings()
        var byNormalized: [String: [String]] = [:]
        for key in strings.keys {
            byNormalized[key.replacingOccurrences(of: "...", with: "…"), default: []]
                .append(key)
        }
        let collisions = byNormalized.filter { $0.value.count > 1 }
        XCTAssertTrue(
            collisions.isEmpty,
            "keys collide after `...` -> `…` normalization; merge them: "
                + collisions.map { "\($0.value)" }.joined(separator: ", "))
    }

    // MARK: 5. Source-scan guard

    /// Reads from the index OF the open paren, returns the call's argument
    /// text up to (not including) the matching close paren.
    private static func callBody(_ chars: [Character], from parenIndex: Int) -> String? {
        var depth = 0
        var inString = false
        var escape = false
        var body: [Character] = []
        var i = parenIndex
        while i < chars.count {
            let c = chars[i]
            if escape {
                escape = false
                if depth > 0 { body.append(c) }
            } else if c == "\\" {
                escape = true
                if depth > 0 { body.append(c) }
            } else if c == "\"" {
                inString.toggle()
                if depth > 0 { body.append(c) }
            } else if inString {
                if depth > 0 { body.append(c) }
            } else if c == "(" {
                depth += 1
                if depth > 1 { body.append(c) }
            } else if c == ")" {
                depth -= 1
                if depth == 0 { return String(body) }
                body.append(c)
            } else if depth > 0 {
                body.append(c)
            }
            i += 1
        }
        return nil
    }

    /// The deliberate English-only `Text("literal")` calls, by file name and
    /// argument prefix. Numeric readouts have nothing translatable in them;
    /// the empty one is a placeholder that gets its content elsewhere.
    private static let bundledCallAllowlist: [(file: String, prefix: String, reason: String)] = [
        ("ChatSearchResultRowView.swift", "\"\"",
            "empty Text placeholder; content arrives elsewhere"),
        ("ContextUsageRingView.swift", "\"\\(tokens.formatted",
            "compact token/percent numeric readout"),
        ("MessageEditingViews.swift", "\"\\(position) / \\(count)",
            "version-counter numeric readout"),
        ("GenUiTool.swift", "\"Tip on $40: \"",
            "OpenUI Lang example in a tool description sent to the model, not SwiftUI"),
    ]

    /// Every `Text("...")` whose argument starts with a string literal must
    /// resolve through the module's catalog: a bare literal compiles to a
    /// `LocalizedStringKey` looked up in `Bundle.main`, which carries no
    /// strings in a SwiftPM build, so the site renders English under every
    /// language. This is the regression guard for the 2026 conversion pass,
    /// which fixed hundreds of sites by script and had nothing to catch the
    /// ones added afterwards. Known hole, documented rather than solved:
    /// `Text(condition ? "a" : "b")` starts with a condition, not a literal,
    /// and so is invisible to this scan.
    func testEveryLiteralTextCallPassesTheModuleBundle() throws {
        var problems: [String] = []
        let enumerator = FileManager.default.enumerator(
            at: sourcesRoot, includingPropertiesForKeys: nil)
        while let url = enumerator?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let source = try String(contentsOf: url, encoding: .utf8)
            let lineOf: (Int) -> Int = { offset in
                source[..<source.index(source.startIndex, offsetBy: min(offset, source.count))]
                    .components(separatedBy: "\n").count
            }
            for trigger in ["Text(", "LocalizedStringKey("] {
                var searchRange = source.startIndex..<source.endIndex
                while let found = source.range(of: trigger, range: searchRange) {
                    let offset = source.distance(from: source.startIndex, to: found.lowerBound)
                    let previous = offset > 0 ? Array(source)[offset - 1] : " "
                    let isBareCall = !previous.isLetter && !previous.isNumber && previous != "_"
                    searchRange = found.upperBound..<source.endIndex
                    guard isBareCall else { continue }
                    guard let body = Self.callBody(
                        Array(source), from: offset + trigger.count - 1)
                    else { continue }
                    guard body.hasPrefix("\"") else { continue }
                    if body.contains("bundle:") { continue }
                    if trigger == "LocalizedStringKey(" {
                        problems.append("\(url.lastPathComponent):\(lineOf(offset)) "
                            + "literal LocalizedStringKey wrapper: \(body.prefix(60))")
                        continue
                    }
                    let allowed = Self.bundledCallAllowlist.contains {
                        url.lastPathComponent == $0.file && body.hasPrefix($0.prefix)
                    }
                    if !allowed {
                        problems.append("\(url.lastPathComponent):\(lineOf(offset)) "
                            + "Text literal without bundle: .module -> \(body.prefix(60))")
                    }
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "unbundled Text literals (add `bundle: .module` and a catalog key, "
                + "or extend the documented allowlist):\n"
                + problems.joined(separator: "\n"))
    }


    // MARK: 7. Every bundled literal resolves to a catalog key

    /// The literal that starts a call body, with escapes resolved -- which is
    /// what `LocalizedStringKey` actually looks up, and therefore what the
    /// catalog must carry as a key. `\u{2022}` is resolved because a literal
    /// spelled that way and one spelled with the character itself are the SAME
    /// key; comparing raw source text would report a false gap for one of them.
    private static func leadingLiteral(_ body: String) -> (key: String, interpolated: Bool)? {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("\"") else { return nil }
        var raw: [Character] = []
        var escape = false
        var closed = false
        for character in trimmed.dropFirst() {
            if escape {
                raw.append(character)
                escape = false
            } else if character == "\\" {
                raw.append(character)
                escape = true
            } else if character == "\"" {
                closed = true
                break
            } else {
                raw.append(character)
            }
        }
        guard closed else { return nil }

        // Scanned on the RAW literal rather than on the whole call body: a
        // LATER argument containing an interpolation must not make this call
        // look interpolated and silently escape the check.
        var interpolated = false
        var scan = raw.startIndex
        while raw.index(after: scan) < raw.endIndex {
            if raw[scan] == "\\", raw[raw.index(after: scan)] == "(" {
                interpolated = true
                break
            }
            scan = raw.index(after: scan)
        }

        var out = ""
        var index = raw.startIndex
        while index < raw.endIndex {
            guard raw[index] == "\\", raw.index(after: index) < raw.endIndex else {
                out.append(raw[index])
                index = raw.index(after: index)
                continue
            }
            let next = raw[raw.index(after: index)]
            if next == "u", raw.index(index, offsetBy: 2) < raw.endIndex,
               raw[raw.index(index, offsetBy: 2)] == "{",
               let close = raw[raw.index(index, offsetBy: 3)...].firstIndex(of: "}"),
               let scalarValue = UInt32(String(raw[raw.index(index, offsetBy: 3)..<close]), radix: 16),
               let scalar = Unicode.Scalar(scalarValue) {
                out.append(Character(scalar))
                index = raw.index(after: close)
                continue
            }
            switch next {
            case "n": out.append("\n")
            case "t": out.append("\t")
            default: out.append(next)
            }
            index = raw.index(index, offsetBy: 2)
        }
        return (out, interpolated)
    }

    /// Passing `bundle: .module` is only HALF of localizing a string: the key
    /// still has to exist in the catalog, and when it does not the site renders
    /// its English source under all 21 languages -- silently, and identically
    /// to never having been converted at all. Test 5 cannot see this, because
    /// it only asks whether the argument is present. That gap is not
    /// hypothetical: it is how 416 bundled literals (58% of the bundled
    /// surface, whole settings paragraphs among them) shipped keyless while the
    /// whole suite stayed green, and it is what this test exists to make
    /// impossible to repeat.
    ///
    /// INTERPOLATED literals are skipped on purpose rather than allowlisted.
    /// `Text("Loading \(name)...", bundle: .module)` looks up a FORMAT STRING
    /// (`Loading %@...`), whose specifier depends on the interpolated
    /// expression's TYPE -- `%@` for a String, `%lld` for an Int -- which this
    /// scan cannot infer from source text. Guessing would either invent keys
    /// nothing looks up, or worse, put a wrong specifier in 21 translations,
    /// which test 2 calls the crash direction. Those call sites are a known,
    /// documented hole (`swift/docs/SWIFT_LOCALIZATION.md`), not a covered case.
    func testEveryBundledLiteralHasACatalogKey() throws {
        let strings = try loadCatalogStrings()
        var problems: [String] = []
        let enumerator = FileManager.default.enumerator(
            at: sourcesRoot, includingPropertiesForKeys: nil)
        while let url = enumerator?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let source = try String(contentsOf: url, encoding: .utf8)
            let lineOf: (Int) -> Int = { offset in
                source[..<source.index(source.startIndex, offsetBy: min(offset, source.count))]
                    .components(separatedBy: "\n").count
            }
            // `AppStrings.localized` takes no `bundle:` argument: it IS the
            // bundled lookup for String values (toasts, alert titles), so its
            // literal needs a key exactly like a bundled `Text` does.
            for trigger in ["Text(", "LocalizedStringKey(", "AppStrings.localized("] {
                var searchRange = source.startIndex..<source.endIndex
                while let found = source.range(of: trigger, range: searchRange) {
                    let offset = source.distance(from: source.startIndex, to: found.lowerBound)
                    let previous = offset > 0 ? Array(source)[offset - 1] : " "
                    let isBareCall = !previous.isLetter && !previous.isNumber && previous != "_"
                    searchRange = found.upperBound..<source.endIndex
                    guard isBareCall else { continue }
                    guard let body = Self.callBody(
                        Array(source), from: offset + trigger.count - 1)
                    else { continue }
                    guard trigger == "AppStrings.localized(" || body.contains("bundle:") else { continue }
                    guard let literal = Self.leadingLiteral(body) else { continue }
                    // A literal carrying an interpolation resolves to a format
                    // string, not to itself; see the note above.
                    if literal.interpolated { continue }
                    if strings[literal.key] == nil {
                        problems.append("\(url.lastPathComponent):\(lineOf(offset)) "
                            + "bundled literal has no catalog key: \(literal.key)")
                    }
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "bundled literals with no catalog key (they render English under "
                + "every language; add the key with all 21 translations, or use "
                + "`Text(verbatim:)` when there is nothing to translate):\n"
                + problems.joined(separator: "\n"))
    }

    // MARK: 8. Key-only initializers outside Text never take a bare literal

    /// The APIs besides `Text` whose string-literal overload is a
    /// `LocalizedStringKey` with no `bundle:` parameter. Each resolves its key
    /// against `Bundle.main`, which carries no strings in a SwiftPM build, so
    /// a literal passed straight in renders English under every language --
    /// and for `.accessibilityLabel` and `.help` it is ALSO what VoiceOver
    /// speaks and the tooltip shows. The bundled spellings are a `Text`
    /// argument (`.help(Text(_, bundle: .module))`) or a `label:` closure.
    ///
    /// Leading-dot triggers are modifiers and always count; bare triggers must
    /// not follow an identifier character or a dot, so `AppButton(` or
    /// `Foo.Label(` are not mistaken for the SwiftUI initializers.
    private static let keyOnlyTriggers = [
        ".help(", ".accessibilityLabel(", ".accessibilityHint(", ".accessibilityValue(",
        "TextField(", "SecureField(", "Button(", "Toggle(", "Picker(", "Label(",
        "Section(", "Stepper(", "Link(", "Menu(", ".confirmationDialog(", ".alert(",
        ".navigationTitle(", "LabeledContent(", "GroupBox(", "DisclosureGroup(",
        "ProgressView(", ".badge(", "CommandMenu(", "ControlGroup(",
    ]

    /// Gate 5 covered only `Text(`; the UI audit of 2026-10-11 found the
    /// rest of the surface -- tooltips, VoiceOver names, placeholders, dialog
    /// titles, `Toggle("")` with no name at all -- English or empty under
    /// every language. An empty literal is a violation too: it is a control
    /// with no accessible name, which `labelsHidden()` on a real label fixes.
    func testKeyOnlyInitializersDoNotTakeBareLiterals() throws {
        var problems: [String] = []
        let enumerator = FileManager.default.enumerator(
            at: sourcesRoot, includingPropertiesForKeys: nil)
        while let url = enumerator?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let source = try String(contentsOf: url, encoding: .utf8)
            let characters = Array(source)
            let lineOf: (Int) -> Int = { offset in
                source[..<source.index(source.startIndex, offsetBy: min(offset, source.count))]
                    .components(separatedBy: "\n").count
            }
            for trigger in Self.keyOnlyTriggers {
                var searchRange = source.startIndex..<source.endIndex
                while let found = source.range(of: trigger, range: searchRange) {
                    let offset = source.distance(from: source.startIndex, to: found.lowerBound)
                    searchRange = found.upperBound..<source.endIndex
                    if !trigger.hasPrefix(".") {
                        let previous = offset > 0 ? characters[offset - 1] : " "
                        if previous.isLetter || previous.isNumber || previous == "_" || previous == "." {
                            continue
                        }
                    }
                    guard let body = Self.callBody(
                        characters, from: offset + trigger.count - 1)
                    else { continue }
                    let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard trimmed.hasPrefix("\"") else { continue }
                    let preview = trimmed.split(whereSeparator: \.isNewline).joined(separator: " ")
                    problems.append("\(url.lastPathComponent):\(lineOf(offset)) "
                        + "\(trigger) takes a bare literal -> \(preview.prefix(60))")
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "key-only initializers with a bare literal (pass `Text(\"...\", bundle: .module)` "
                + "or use the `label:` closure form, and add the catalog key):\n"
                + problems.joined(separator: "\n"))
    }

    // MARK: 9. Enum-backed display strings are catalog keys

    /// Fixed English held in an enum and rendered through
    /// `Text(LocalizedStringKey(value), bundle: .module)` is invisible to the
    /// source scans: the call site passes a variable, not a literal. Nine
    /// Settings tab titles and every "Applies ..." timing hint shipped with no
    /// key that way, English under every language beside translated
    /// neighbors (UI audit 2026-10-11). Each enum the UI renders like this is
    /// listed here, so a new case without a key reddens instead of shipping.
    @MainActor
    func testEnumBackedDisplayStringsAreCatalogKeys() throws {
        let strings = try loadCatalogStrings()
        var values: [(source: String, value: String)] = []
        for tab in AppSettingsView.SettingsTab.allCases {
            values.append(("SettingsTab.title", tab.title))
            values.append(("SettingsTab.category", tab.category))
        }
        for timing in [SettingsApplicationTiming.immediate, .nextTurn, .modelReload, .relaunch, .action] {
            values.append(("SettingsApplicationTiming", timing.rawValue))
        }
        for section in AppModel.AppNavigationSection.allCases {
            values.append(("AppNavigationSection.title", section.title))
            values.append(("AppNavigationSection.modeTitle", section.modeTitle))
        }
        // A computed String, not an enum: every value it returns, by hand.
        for title in ["Transcribe", "Read aloud", "Generate speech", "Restyle song", "Repaint song", "Generate music", "Run"] {
            values.append(("AudioWorkspaceController.runTitle", title))
        }
        for mode in AppModel.AppInteractionMode.allCases {
            values.append(("AppInteractionMode.title", mode.title))
        }
        for mode in StatusBarViewMode.allCases {
            values.append(("StatusBarViewMode.label", mode.label))
        }
        for appearance in AppAppearance.allCases {
            values.append(("AppAppearance.label", appearance.label))
        }
        for size in AppTextSize.allCases {
            values.append(("AppTextSize.label", size.label))
        }
        for tab in APIWorkspaceTab.allCases {
            values.append(("APIWorkspaceTab.title", tab.title))
        }
        for mode in ImagesWorkspaceMode.allCases {
            values.append(("ImagesWorkspaceMode.title", mode.title))
        }
        for preset in VectorizePreset.allCases {
            values.append(("VectorizePreset.title", preset.title))
        }
        for option in AppKvBitsOption.allCases {
            values.append(("AppKvBitsOption.menuLabel", option.menuLabel))
        }
        for option in AppExpertSlotsWiringOption.allCases {
            values.append(("AppExpertSlotsWiringOption.menuLabel", option.menuLabel))
        }
        for option in AppInt4StripsOption.allCases {
            values.append(("AppInt4StripsOption.menuLabel", option.menuLabel))
        }
        for option in AppExpertResidencyOption.allCases {
            values.append(("AppExpertResidencyOption.menuLabel", option.menuLabel))
        }
        for option in AppSpeculationOption.allCases {
            values.append(("AppSpeculationOption.menuLabel", option.menuLabel))
        }
        for option in AppSpeculativeDrafterOption.allCases {
            values.append(("AppSpeculativeDrafterOption.menuLabel", option.menuLabel))
        }
        for kind in InstalledModelKind.allCases {
            values.append(("InstalledModelKind.title", kind.title))
        }
        // The Installed filter bar renders each raw value as a key.
        for filter in ModelManagerView.ArchitectureFilter.allCases {
            values.append(("ModelManagerView.ArchitectureFilter", filter.rawValue))
        }
        // OC-02: the Notifications section renders these as keys.
        for event in AttentionEvent.allCases {
            values.append(("AttentionEvent.settingsTitle", event.settingsTitle))
        }
        values.append(("AttentionSound.none", AttentionSound.none.settingsTitle))
        // OC-08: the call panel renders each state's title as a key.
        let callStates: [VoiceCallState] = [.idle, .preparing, .listening, .thinking, .speaking, .paused, .failed("")]
        for state in callStates {
            values.append(("VoiceCallState.titleKey", state.titleKey))
        }
        for mode in WorktreeTabMode.allCases {
            values.append(("WorktreeTabMode.title", mode.title))
        }
        // The treemap reads the status label through AppStrings.localized.
        for status in [WorktreeFileChange.Status.modified, .added, .deleted, .renamed, .untracked, .ignored, .unknown] {
            values.append(("WorktreeFileChange.Status.label", status.label))
        }
        // Audio model pickers render the engine name and its tooltip as keys.
        for label in AudioEngineLabel.allCases {
            values.append(("AudioEngineLabel.title", label.title))
            values.append(("AudioEngineLabel.tooltip", label.tooltip))
        }
        for description in AudioModelDescription.all.values {
            values.append(("AudioModelDescription.summary", description.summary))
        }
        for section in KeyboardShortcutCatalog.sections {
            values.append(("KeyboardShortcutSection.title", section.title))
            for row in section.rows {
                values.append(("KeyboardShortcutRow.label", row.label))
            }
        }
        // The Audio library and Record page render these titles as keys.
        for preset in AudioRecordingPreset.allCases {
            values.append(("AudioRecordingPreset.titleKey", preset.titleKey))
        }
        // The Speech-to-Text pill renders each mode's title as a key.
        for mode in SpeechToTextMode.allCases {
            values.append(("SpeechToTextMode.titleKey", mode.titleKey))
            // The models popover and Installed name each job per mode.
            for job in SpeechToTextJob.allCases {
                values.append(("SpeechToTextMode.titleKey(for:)", mode.titleKey(for: job)))
            }
        }
        for job in SpeechToTextJob.allCases {
            values.append(("SpeechToTextJob.hintKey", job.hintKey))
        }
        // Installed > Audio renders each list section header as a key.
        for group in AudioInstalledEntry.Group.allCases {
            values.append(("AudioInstalledEntry.Group.titleKey", group.titleKey))
        }
        for group in AudioDiscoverCatalog.Group.allCases {
            values.append(("AudioDiscoverCatalog.Group.titleKey", group.titleKey))
        }
        for status in [AudioLibraryItem.Status.draft, .recording, .processing, .completed, .interrupted, .failed] {
            values.append(("AudioLibraryItem.Status.audioTitle", status.audioTitle))
        }
        for filter in AudioLibraryFilter.allCases {
            values.append(("AudioLibraryFilter.titleKey", filter.titleKey))
        }
        for group in AudioDateGroup.allCases {
            values.append(("AudioDateGroup.titleKey", group.titleKey))
        }
        for lane in AudioSearchLane.allCases {
            values.append(("AudioSearchLane.titleKey", lane.titleKey))
        }
        // The composer's Add menu renders each command summary as a key.
        for command in BuiltInSlashCommand.all {
            values.append(("BuiltInSlashCommand.summary", command.summary))
        }
        // Settings search renders each generated entry's title as a key.
        for entry in SettingsControlCatalog.entries {
            values.append(("SettingsControlCatalog.title", entry.title))
        }
        // The libraries section (tasks 6.1 and 6.2): a library's status and
        // the actions on its row render their titles as keys.
        for status in LibraryRowStatus.allCases {
            values.append(("LibraryRowStatus.title", status.title))
        }
        for action in LibraryRowAction.allCases {
            values.append(("LibraryRowAction.title", action.title))
        }
        // The Installed Models list (tasks 6.4 and 6.5): the status words of an
        // offline or missing row, and the group modes the sort menu renders as
        // keys (a new mode is easy to add as an enum case and forget as a key).
        for status in InstalledRowStatus.allCases {
            values.append(("InstalledRowStatus.title", status.title))
        }
        for option in ModelManagerView.GroupOption.allCases {
            values.append(("ModelManagerView.GroupOption.rawValue", option.rawValue))
        }
        // The move sheet (task 6.11): the phase line under the progress bar.
        for phase in MoveProgress.Phase.allCases {
            values.append(("MoveProgress.Phase.title", phase.title))
        }
        for category in AppToolCategory.allCases {
            values.append(("AppToolCategory.label", category.label))
        }
        // Trait steering: the extract sheet and the composer's steering menu
        // render each trait's title and summary as keys, and the sheet's
        // trait rows render the pack's mode through its menu label.
        for trait in SteeringTrait.allCases {
            values.append(("SteeringTrait.title", trait.title))
            values.append(("SteeringTrait.summary", trait.summary))
        }
        for mode in AppSteeringModeOption.allCases {
            values.append(("AppSteeringModeOption.menuLabel", mode.menuLabel))
        }
        for isPinned in [false, true] {
            values.append((
                "MessageActionBarView.standingInstructionName",
                MessageActionBarView.standingInstructionName(isPinned: isPinned)))
        }
        let missing = values.filter { strings[$0.value] == nil }
            .map { "\($0.source): \($0.value)" }
        XCTAssertTrue(
            missing.isEmpty,
            "enum-backed display strings with no catalog key (add each with all "
                + "21 translations):\n" + missing.joined(separator: "\n"))
    }

    // MARK: 10. Non-Latin scripts are not English or transliterated

    /// Gate 1 checks that every translation is non-empty, which an English
    /// paraphrase or a Latin transliteration satisfies. Both shipped: the
    /// Codemode caption read "Batch-executes MCP tool calls..." in Japanese
    /// and Russian, and eight Russian image-model strings were transliterated
    /// ("Vse podobrannye varianty"). For a language written in another
    /// script, a value of three or more ASCII words is one of those two
    /// defects. Format specifiers are removed before counting, and an entry
    /// identical to its key (a file name such as SOUL.md) is allowed.
    func testNonLatinScriptTranslationsAreNotLatinProse() throws {
        let strings = try loadCatalogStrings()
        let nonLatin = ["ar", "he", "hi", "ja", "ko", "ru", "uk", "zh-Hans", "zh-Hant"]
        var problems: [String] = []
        for (key, node) in strings {
            guard let localizations = (node as? [String: Any])?["localizations"] as? [String: Any]
            else { continue }
            for language in nonLatin {
                guard let entry = localizations[language] else { continue }
                for unit in stringUnits(entry) where unit.value != key {
                    let stripped = unit.value.replacingOccurrences(
                        of: #"%(\d+\$)?(lld|ld|lf|d|@|f)"#, with: "", options: .regularExpression)
                    guard stripped.unicodeScalars.allSatisfy(\.isASCII) else { continue }
                    let words = stripped.split(whereSeparator: { !$0.isLetter }).filter { $0.count >= 3 }
                    if words.count >= 3 {
                        problems.append("\(language): \(key.prefix(60)) -> \(unit.value.prefix(60))")
                    }
                }
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "translations in a non-Latin-script language that are English or transliterated:\n"
                + problems.sorted().joined(separator: "\n"))
    }

    // MARK: 6. greetings.json parity

    /// The greetings are a deliberate SECOND translation surface -- content
    /// data (100 phrases x 21 languages), not UI chrome, so they live outside
    /// the catalog in `Resources/greetings.json`. That independence is what
    /// this test pins: the greeting data must cover exactly the languages the
    /// picker offers, in both directions, or one system drifts from the other.
    func testGreetingsCoverTheSameLanguagesAsThePicker() throws {
        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "greetings", withExtension: "json"),
            "greetings.json missing from the compiled resource bundle")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let greetings = try XCTUnwrap(
            (json as? [String: Any])?["greetings"] as? [[String: Any]])
        XCTAssertFalse(greetings.isEmpty, "greetings.json parsed empty")

        let offered = Set(offeredLanguages.map { $0.lowercased() })
        var problems: [String] = []
        for greeting in greetings {
            let id = greeting["id"] as? String ?? "<no id>"
            let translations = try XCTUnwrap(
                greeting["translations"] as? [String: String], "\(id): no translations")
            let covered = Set(translations.keys.map { $0.lowercased() })
            if covered != offered {
                let missing = offered.subtracting(covered).sorted()
                let extra = covered.subtracting(offered).sorted()
                problems.append(
                    "\(id): missing \(missing), unknown \(extra)")
            }
            for (language, phrase) in translations where phrase.isEmpty {
                problems.append("\(id): empty phrase for \(language)")
            }
        }
        XCTAssertTrue(
            problems.isEmpty,
            "greetings.json language coverage drifted from AppLanguage:\n"
                + problems.joined(separator: "\n"))
    }
}
