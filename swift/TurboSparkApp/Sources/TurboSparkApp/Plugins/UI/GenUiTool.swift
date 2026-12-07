import Foundation
import TurboSpark

/// Schema and executor for `gen_ui_render`. The model passes an OpenUI Lang
/// program (`source`); the executor only validates it through
/// `GenUi.render` and says what it accepted, and the chat draws the card from
/// the same program. The usual path is an `openui-lang` fence in the reply
/// (no tool call needed); this tool is the fallback for agent profiles.
///
/// **Ladder position:** category `.automation` and risk `safe`, because the
/// call has no effect outside the chat: no file, no network, no process, no
/// tool authority (the component library declares no functions or actions,
/// and `Query`, `Mutation` and `@Run` are never executed), and a button only
/// fills the composer draft. If a future component could do any of those,
/// this entry has to move up first.
public enum GenUiToolDefinitions {
    /// The example in the `source` description. A test renders it, so the
    /// program a model copies is known to draw.
    static let sourceExample = """
        root = Card("Tip", [s, t])
        $pct = 15
        s = Slider("Tip", $pct, 0, 30, 1, "%")
        t = Text("Tip on 40 USD: " + @Round(40 * $pct / 100, 2) + " USD")
        """

    public static let render = OpenAITool.function(
        name: "gen_ui_render",
        description: """
            Show a small interactive card in the chat for a question with a visual part: \
            sliders, steppers, toggles, pickers, text that follows them, a table, a bar chart, \
            and buttons that draft a follow-up message. The card is drawn by the app from an \
            OpenUI Lang program; it cannot contain HTML or script and cannot call tools or reach \
            the network. A button's @ToAssistant only fills the message box with text the person \
            sends themselves. Use it sparingly, once per question, only when adjusting values \
            beats a table in text.
            """,
        parameters: .object(
            properties: [
                "source": .string(description: """
                    An OpenUI Lang program, one statement per line, root first. Components (positional \
                    arguments): Card(title, children[]) is the root; Stack(children[], "column"|"row"); \
                    Text(text, "heading"|"body"|"caption"); Slider(label, $var, min, max, step?, unit?); \
                    Stepper(label, $var, min, max, step?, unit?); Toggle(label, $var); \
                    Picker(label, options[], $var); Table(header[], rows[][]); Bars(title, [Bar(label, value)]); \
                    Button(label, @ToAssistant("message") | @Set($var, value) | @Reset($var)). \
                    Declare state as $var = default. Example (lines joined by \\n): \
                    \(sourceExample.replacingOccurrences(of: "\n", with: "\\n"))
                    """),
            ],
            required: ["source"]
        )
    )

    public static let all: [OpenAITool] = [render]
}

enum GenUiRenderExecutor {
    /// At most this many error lines go back to the model.
    static let maxFeedbackLines = 8

    /// Validates the program. A failure lists genui's errors (code, statement,
    /// path, hint) so the model can correct it and call again.
    static func execute(arguments: [String: String]) throws -> String {
        guard let source = arguments["source"], !source.isEmpty else {
            throw failure(1, "gen_ui_render needs a 'source' OpenUI Lang program.")
        }
        let render: GenUiRender
        do {
            render = try GenUi.render(source, isFinal: true)
        } catch {
            throw failure(2, "The card could not be checked: \(error.localizedDescription)")
        }
        let feedback = render.blockingErrors.prefix(maxFeedbackLines).map { "- " + $0.modelFeedback }
        guard let card = GenUiTree.card(from: render) else {
            let detail = feedback.isEmpty ? "- the root must be a Card with at least one drawable child" : feedback.joined(separator: "\n")
            throw failure(3, "The card was rejected:\n\(detail)\nFix it and call gen_ui_render again.")
        }
        // A statement that does not parse is left out without an error; the
        // only trace is a name the card uses but nothing defines. Drawing the
        // rest would show a card with its results silently missing.
        if !render.unresolved.isEmpty {
            let names = render.unresolved.prefix(maxFeedbackLines).joined(separator: ", ")
            throw failure(4, "The card was rejected: these names are used but never defined, "
                + "usually because their statement did not parse (for example ^ or **, which "
                + "OpenUI Lang does not have): \(names)\nFix it and call gen_ui_render again.")
        }
        var result = "Showed an interactive card \"\(card.title)\" in the chat. "
            + "The person can adjust it; follow-ups arrive as drafts they send themselves."
        if !feedback.isEmpty {
            result += "\nSome parts were left out:\n" + feedback.joined(separator: "\n")
        }
        return result
    }

    private static func failure(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "TurboSparkGenUi", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }
}
