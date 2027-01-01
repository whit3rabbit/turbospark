import Anima
import Foundation
import TurboSpark

extension AppModel {
    /// The most LoRAs one image can use.
    static let maximumImageLoRAs = AnimaLoRA.maximumCount

    var imageModelTakesLoRAs: Bool {
        selectedImageModel.map { ImageModelFamily.family(for: $0.modelID) } == "anima-turbo"
    }

    func setImageLoRA(_ name: String, on: Bool) {
        if !on {
            imageLoRAs.removeAll { $0.name == name }
        } else if !imageLoRAs.contains(where: { $0.name == name }),
                  imageLoRAs.count < Self.maximumImageLoRAs {
            imageLoRAs.append(ImageLoRA(name: name))
        }
    }

    /// Adds a LoRA's trigger word to the prompt, once. An applied style stays
    /// last, because `setImageStyle` only removes its text from the end.
    func insertImageTrigger(_ word: String) {
        let style = appliedImageStyleID.flatMap { AppImageStyleCatalog.style(id: $0)?.prompt }
        let text = Self.insertingTrigger(word, into: promptText, style: style)
        if text != promptText { writePromptTextDirectly(text) }
    }

    static func insertingTrigger(_ word: String, into prompt: String, style: String?) -> String {
        let used = prompt.split(separator: ",").contains {
            $0.trimmingCharacters(in: .whitespacesAndNewlines)
                .caseInsensitiveCompare(word) == .orderedSame
        }
        if used { return prompt }
        let own = style.map { removingAppliedStyleText($0, from: prompt) } ?? prompt
        let base = own.trimmingCharacters(in: .whitespacesAndNewlines)
        let joined = base.isEmpty ? word : base + (base.hasSuffix(",") ? " " : ", ") + word
        guard let style, own != prompt else { return joined }
        return joined + ", " + style
    }
}
