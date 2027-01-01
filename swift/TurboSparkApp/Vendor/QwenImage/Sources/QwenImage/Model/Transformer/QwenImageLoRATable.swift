import ImageLoRAEngine

extension LoRATable {
  /// Every linear layer of Qwen-Image 2.1, base and Turbo alike.
  /// `QwenImageLoRATests` compares this with the modules. A joined `gate_up`
  /// holds the gate and then the projection, as in mflux
  /// (`qwen21_lora_mapping.py`).
  public static let qwenImage21: LoRATable = {
    var table = LoRATable(model: "Qwen-Image 2.1")
    func add(_ names: [String], _ path: String, _ inputs: Int, _ outputs: Int) {
      table.add(names, [.init(path: path, inputs: inputs, outputs: outputs)])
    }
    let width = 4096
    let hidden = 3 * width

    add(["img_in"], "img_in", 64, width)
    add(["txt_in.in_layer"], "txt_in.in_layer", 4096, width)
    add(["txt_in.out_layer"], "txt_in.out_layer", width, width)
    for (name, inputs) in [("linear_1", 256), ("linear_2", width)] {
      let path = "time_text_embed.\(name)"
      add([path, "time_text_embed.timestep_embedder.\(name)"], path, inputs, width)
    }
    add(["modulation.1"], "modulation.layers.0", width, 4 * width)
    add(["norm_out.linear"], "norm_out.linear", width, width)
    add(["proj_out"], "proj_out", width, 64)
    for index in 0..<32 {
      let block = "transformer_blocks.\(index)"
      for name in ["to_q", "to_k", "to_v"] {
        let path = "\(block).attn.\(name)"
        add([path], path, width, width)
      }
      add(["\(block).attn.to_out.0"], "\(block).attn.to_out.layers.0", width, width)
      let gate = "\(block).img_mlp.gate_layer"
      let projection = "\(block).img_mlp.proj"
      for path in [gate, projection] { add([path], path, width, hidden) }
      table.add(
        ["\(block).img_mlp.gate_up"],
        [gate, projection].map { .init(path: $0, inputs: width, outputs: hidden) })
      add(["\(block).img_mlp.out"], "\(block).img_mlp.out", hidden, width)
    }
    return table
  }()
}
