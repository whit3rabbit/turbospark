import ImageLoRAEngine

public typealias AnimaLoRA = LoRAInput

extension LoRATable {
  /// Every linear layer of Anima Turbo. `AnimaLoRATests` compares this with
  /// the modules.
  public static let anima: LoRATable = {
    var table = LoRATable(model: "Anima")
    enum Component: String { case transformer, adapter }
    func add(
      _ component: Component, _ name: String, _ path: String, _ inputs: Int, _ outputs: Int
    ) {
      let prefix = component == .adapter ? AnimaWeights.adapterPrefix : ""
      table.add(
        [prefix + name],
        [.init(component: component.rawValue, path: path, inputs: inputs, outputs: outputs)])
    }
    func modulation(_ name: String, chunks: Int) {
      add(.transformer, "\(name).1", "\(name).down", 2048, 256)
      add(.transformer, "\(name).2", "\(name).up", 256, chunks * 2048)
    }

    add(.transformer, "x_embedder.proj.1", "x_embedder", 68, 2048)
    add(.transformer, "t_embedder.1.linear_1", "t_embedder.linear_1", 2048, 2048)
    add(.transformer, "t_embedder.1.linear_2", "t_embedder.linear_2", 2048, 6144)
    modulation("final_layer.adaln_modulation", chunks: 2)
    add(.transformer, "final_layer.linear", "final_layer.linear", 2048, 64)
    for index in 0..<28 {
      let block = "blocks.\(index)"
      for (attention, context) in [("self_attn", 2048), ("cross_attn", 1024)] {
        for (layer, inputs) in [
          ("q_proj", 2048), ("k_proj", context), ("v_proj", context), ("output_proj", 2048),
        ] {
          let name = "\(block).\(attention).\(layer)"
          add(.transformer, name, name, inputs, 2048)
        }
      }
      add(.transformer, "\(block).mlp.layer1", "\(block).mlp.layer1", 2048, 8192)
      add(.transformer, "\(block).mlp.layer2", "\(block).mlp.layer2", 8192, 2048)
      for part in ["self_attn", "cross_attn", "mlp"] {
        modulation("\(block).adaln_modulation_\(part)", chunks: 3)
      }
    }
    for index in 0..<6 {
      let block = "blocks.\(index)"
      for attention in ["self_attn", "cross_attn"] {
        for layer in ["q_proj", "k_proj", "v_proj", "o_proj"] {
          let name = "\(block).\(attention).\(layer)"
          add(.adapter, name, name, 1024, 1024)
        }
      }
      add(.adapter, "\(block).mlp.0", "\(block).mlp.fc1", 1024, 4096)
      add(.adapter, "\(block).mlp.2", "\(block).mlp.fc2", 4096, 1024)
    }
    add(.adapter, "out_proj", "out_proj", 1024, 1024)
    return table
  }()
}
