import ImageLoRAEngine

extension LoRATable {
  /// Every linear layer of Z-Image. `ZImageLoRATests` compares this with the
  /// modules. Joined `qkv` layers hold q, k and v in that order, as in mflux
  /// (`z_image_lora_mapping.py`).
  public static let zImage: LoRATable = {
    var table = LoRATable(model: "Z-Image")
    func add(_ names: [String], _ path: String, _ inputs: Int, _ outputs: Int) {
      table.add(names, [.init(path: path, inputs: inputs, outputs: outputs)])
    }
    let width = 3840
    let hidden = 10_240

    add(["x_embedder", "all_x_embedder.2-1"], "all_x_embedder.2-1", 64, width)
    add(["cap_embedder.1"], "capEmbedLinear", 2560, width)
    add(["t_embedder.mlp.0"], "t_embedder.mlp.0", 256, 1024)
    add(["t_embedder.mlp.2"], "t_embedder.mlp.2", 1024, 256)
    for (name, inputs, outputs) in [("linear", width, 64), ("adaLN_modulation.1", 256, width)] {
      let path = "all_final_layer.2-1.\(name)"
      add(["final_layer.\(name)", path], path, inputs, outputs)
    }
    for (group, count) in [("layers", 30), ("noise_refiner", 2), ("context_refiner", 2)] {
      for index in 0..<count {
        let block = "\(group).\(index)"
        // The context refiner has no timestep to follow.
        if group != "context_refiner" {
          let path = "\(block).adaLN_modulation.0"
          add([path], path, 256, 4 * width)
        }
        let heads = ["to_q", "to_k", "to_v"].map { "\(block).attention.\($0)" }
        for path in heads { add([path], path, width, width) }
        table.add(
          ["\(block).attention.qkv"],
          heads.map { .init(path: $0, inputs: width, outputs: width) })
        let out = "\(block).attention.to_out.0"
        add([out, "\(block).attention.out"], out, width, width)
        for (name, inputs, outputs) in [
          ("w1", width, hidden), ("w2", hidden, width), ("w3", width, hidden),
        ] {
          let path = "\(block).feed_forward.\(name)"
          add([path], path, inputs, outputs)
        }
      }
    }
    return table
  }()
}
