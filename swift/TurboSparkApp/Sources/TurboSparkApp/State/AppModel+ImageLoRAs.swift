import Foundation
import ImageLoRAEngine
import TurboSpark

extension AppModel {
    /// The most LoRAs one image can use.
    static let maximumImageLoRAs = LoRAInput.maximumCount

    /// Nil when the selected model takes no LoRAs.
    var imageLoRAModel: ImageLoRAModel? {
        selectedImageModel.flatMap { ImageLoRAModel(modelID: $0.modelID) }
    }

    /// The selected model's LoRAs for the next image.
    var imageLoRAs: [ImageLoRA] {
        get { imageLoRAModel.flatMap { imageLoRASelections[$0] } ?? [] }
        set { if let imageLoRAModel { imageLoRASelections[imageLoRAModel] = newValue } }
    }

    /// The model to select to make an image again, when its LoRAs belong to
    /// one that is not selected.
    func imageLoRAModelToSelect(for loras: [ImageLoRA]) -> ImageLoRAModel? {
        guard !loras.isEmpty else { return nil }
        let shelf = ImageLoRAShelf.shared
        shelf.reload()
        func has(_ model: ImageLoRAModel) -> Bool {
            let names = Set(shelf.entries(for: model).map(\.name))
            return loras.allSatisfy { names.contains($0.name) }
        }
        if let imageLoRAModel, has(imageLoRAModel) { return nil }
        return ImageLoRAModel.allCases.first { $0 != imageLoRAModel && has($0) }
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
