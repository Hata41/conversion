use std::path::PathBuf;

use burn_import::onnx::ModelGen;

fn main() {
    let models = ["linear_proj", "layer_norm", "ffn", "attention", "binpack"];

    let mut generator = ModelGen::new();
    generator.out_dir("model");

    for model in models {
        let onnx_rel_path = format!("../shared_data/{model}.onnx");
        println!("cargo:rerun-if-changed={onnx_rel_path}");

        let onnx_path = PathBuf::from(&onnx_rel_path);
        if !onnx_path.exists() {
            panic!(
                "ONNX file not found at {:?}. Run python_exporter/export.py first.",
                onnx_path
            );
        }

        generator.input(&onnx_rel_path);
    }

    // Generate Burn model source code from ONNX files during compilation.
    generator.run_from_script();
}
