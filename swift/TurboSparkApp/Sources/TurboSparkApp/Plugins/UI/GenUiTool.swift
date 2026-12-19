import Foundation
import TurboSpark

/// Schema and executor for `gen_ui_render`. The model passes an OpenUI Lang
/// program (`card`); the executor only validates it through
/// `GenUi.renderCard` and says what it accepted, and the chat draws the card
/// from the same program. The usual path is a `ui` fence in the reply (no
/// tool call needed); this tool is the fallback for agent profiles.
///
/// **Ladder position:** category `.automation` and risk `safe`, because the
/// call has no effect outside the chat: no file, no network, no process, no
/// tool authority (the component library's functions only compute values,
/// and `Query`, `Mutation` and `@Run` are never executed), and a button only
/// fills the composer draft. If a future component could do any of those,
/// this entry has to move up first.
public enum GenUiToolDefinitions {
    /// The example in the `card` description. A test renders it, so the
    /// program a model copies is known to draw.
    static let cardExample = """
        root = Col([title, s, t])
        $pct = 15
        title = Title("Tip")
        s = Slider($pct, 0, 30, 1, "Tip", "%")
        t = Text("Tip on $40: " + @Format(40 * $pct / 100, "currency"))
        """

    public static let render = OpenAITool.function(
        name: "gen_ui_render",
        description: """
            Show a small interactive card in the chat for a question with a visual part: \
            sliders, fields and pickers, text that follows them, tables and charts, and buttons \
            that draft a follow-up message. The card is drawn by the app from an OpenUI Lang \
            program; it cannot contain HTML or script and cannot call tools or reach the \
            network. A button's @ToAssistant only fills the message box with text the person \
            sends themselves. Use it sparingly, once per question, only when adjusting values \
            beats a table in text.
            """,
        parameters: .object(
            properties: [
                "card": .string(description: """
                    An OpenUI Lang program, one `name = expression` per line, root first. Arguments are \
                    positional. Layout: Col(children[]) is the root; Row(children[]); Box(children[]); \
                    Grid(children[], columns?); Card(children[], "outline"|"soft"); Divider(); Spacer(). \
                    Text: Title(text, "sm"|"md"|"lg"|"xl"|"2xl"|"3xl"); Text(text); Caption(text); \
                    Badge(text, "neutral"|"info"|"success"|"warning"|"danger"); List(items[], "bullet"|"number"|"none") \
                    of strings or ListItem(title, description?, marker?); Markdown(text); Quote(text, cite?); \
                    Code(code, language?). Inputs, first argument a $variable: Slider($var, min, max, step?, label?, unit?); \
                    Input($var, label?, "text"|"number"); Select($var, options[], label?); \
                    SegmentedControl($var, options[]); RadioGroup($var, options[], label?); Checkbox($var, label). \
                    Button(label, @ToAssistant("message") | @Set($var, value) | @Reset($var)). \
                    Data: Table(columns[], rows[][]); Chart("bar"|"line"|"area"|"pie"|"donut"|"scatter", rows[{}], xKey, seriesKeys[]?). \
                    Declare state as $var = default. Powers are @Pow(a, b); there is no ^. Example (lines joined by \\n): \
                    \(cardExample.replacingOccurrences(of: "\n", with: "\\n"))
                    """),
            ],
            required: ["card"]
        )
    )

    public static let all: [OpenAITool] = [render]
}

enum GenUiRenderExecutor {
    /// At most this many error lines go back to the model.
    static let maxFeedbackLines = 8

    /// The program a call carries and its library. `source` is read only to
    /// draw calls saved before the `ui` library; `execute` refuses it.
    static func program(in arguments: [String: String]) -> (source: String, library: GenUiLibrary)? {
        if let card = arguments["card"], !card.isEmpty { return (card, .cards) }
        if let source = arguments["source"], !source.isEmpty { return (source, .legacy) }
        return nil
    }

    /// Validates the program. A failure lists genui's findings (code,
    /// statement, path, hint) so the model can correct it and call again.
    static func execute(arguments: [String: String]) throws -> String {
        guard let source = arguments["card"], !source.isEmpty else {
            throw failure(1, "gen_ui_render needs a 'card' OpenUI Lang program.")
        }
        let render: GenUiRender
        do {
            render = try GenUi.renderCard(source, isFinal: true)
        } catch {
            throw failure(2, "The card could not be checked: \(error.localizedDescription)")
        }
        // Text the parser dropped or cut leaves no error, only a card with a
        // wrong or missing value ((1 + 2)^3 draws 3), so it is refused.
        let lost = render.diagnostics.filter { $0.severity == "error" }.map(\.modelFeedback)
            + render.unresolved.map { "[undefined] \($0): used, but never defined" }
        let errors = render.blockingErrors.map(\.modelFeedback)
        func lines(_ findings: [String]) -> String {
            findings.prefix(maxFeedbackLines).map { "- " + $0 }.joined(separator: "\n")
        }
        guard let card = GenUiCardsTree.card(from: render), lost.isEmpty else {
            let found = lost + errors
            let detail = found.isEmpty ? "- root must be a Col with at least one drawable child" : lines(found)
            throw failure(3, "The card was rejected:\n\(detail)\nFix it and call gen_ui_render again.")
        }
        var result = "Showed an interactive card \"\(card.title)\" in the chat. "
            + "The person can adjust it; follow-ups arrive as drafts they send themselves."
        if !errors.isEmpty {
            result += "\nSome parts were left out:\n" + lines(errors)
        }
        if card.isTruncated {
            result += "\nThe card was too large, so its last parts were left out."
        }
        return result
    }

    private static func failure(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "TurboSparkGenUi", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }
}
