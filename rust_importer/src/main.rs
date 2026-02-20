mod linear_proj {
    include!(concat!(env!("OUT_DIR"), "/model/linear_proj.rs"));
}

mod layer_norm {
    include!(concat!(env!("OUT_DIR"), "/model/layer_norm.rs"));
}

mod ffn {
    include!(concat!(env!("OUT_DIR"), "/model/ffn.rs"));
}

mod attention {
    include!(concat!(env!("OUT_DIR"), "/model/attention.rs"));
}

mod binpack {
    include!(concat!(env!("OUT_DIR"), "/model/binpack.rs"));
}

use std::path::Path;

use burn::tensor::{Tensor, TensorData};
use burn_ndarray::NdArray;
use ndarray::{Array1, Array2, Array3};

const TOLERANCE: f32 = 2e-4;

type B = NdArray<f32>;

const LINEAR_PROJ_INPUT_SHAPE: [usize; 2] = [2, 8];
const LINEAR_PROJ_OUTPUT_SHAPE: [usize; 2] = [2, 16];
const LAYER_NORM_SHAPE: [usize; 2] = [2, 8];
const FFN_SHAPE: [usize; 2] = [2, 8];
const ATTENTION_SHAPE: [usize; 3] = [2, 4, 8];

const BINPACK_ITEM_DIMS_SHAPE: [usize; 2] = [25, 3];
const BINPACK_ITEM_FEATURES_SHAPE: [usize; 2] = [25, 4];
const BINPACK_GROUP_COUNTS_SHAPE: [usize; 2] = [25, 1];
const BINPACK_ITEM_MASK_SHAPE: [usize; 1] = [25];
const BINPACK_EMS_DIMS_SHAPE: [usize; 2] = [50, 3];
const BINPACK_EMS_MASK_SHAPE: [usize; 1] = [50];
const BINPACK_ACTION_MASK_SHAPE: [usize; 3] = [50, 25, 6];
const BINPACK_OUTPUT_SHAPE: [usize; 1] = [7500];

fn load_npy_1d(path: &Path) -> Result<Array1<f32>, Box<dyn std::error::Error>> {
    let array: Array1<f32> = ndarray_npy::read_npy(path)?;
    Ok(array)
}

fn load_npy_2d(path: &Path) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
    let array: Array2<f32> = ndarray_npy::read_npy(path)?;
    Ok(array)
}

fn load_npy_3d(path: &Path) -> Result<Array3<f32>, Box<dyn std::error::Error>> {
    let array: Array3<f32> = ndarray_npy::read_npy(path)?;
    Ok(array)
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Output length mismatch: actual={} expected={}",
        actual.len(),
        expected.len()
    );

    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tolerance,
            "Mismatch at index {i}: actual={a} expected={e} |diff|={diff} > tolerance={tolerance}"
        );
    }
}

fn run_single_check<M>(
    name: &str,
    input_shape: [usize; 2],
    output_shape: [usize; 2],
    model: M,
) -> Result<(), Box<dyn std::error::Error>>
where
    M: Fn(Tensor<B, 2>) -> Tensor<B, 2>,
{
    let shared_data = Path::new("../shared_data");
    let input_path = shared_data.join(format!("{name}_input.npy"));
    let expected_path = shared_data.join(format!("{name}_expected.npy"));

    if !input_path.exists() || !expected_path.exists() {
        return Err(format!(
            "Missing {name}_input.npy or {name}_expected.npy. Run python_exporter/export.py first."
        )
        .into());
    }

    let input_array = load_npy_2d(&input_path)?;
    let expected_array = load_npy_2d(&expected_path)?;

    if input_array.shape() != input_shape {
        return Err(format!(
            "{name}: unexpected input shape {:?}, expected {:?}",
            input_array.shape(),
            input_shape
        )
        .into());
    }

    if expected_array.shape() != output_shape {
        return Err(format!(
            "{name}: unexpected expected-output shape {:?}, expected {:?}",
            expected_array.shape(),
            output_shape
        )
        .into());
    }

    let device = Default::default();

    let input_values: Vec<f32> = input_array.iter().copied().collect();
    let expected_values: Vec<f32> = expected_array.iter().copied().collect();

    let input_tensor = Tensor::<B, 2>::from_data(TensorData::new(input_values, input_shape), &device);
    let output_tensor = model(input_tensor);

    let output_data = output_tensor.into_data();
    let output_values = output_data
        .as_slice::<f32>()
        .map_err(|_| "Failed to view Burn output tensor as f32 slice")?;

    assert_close(output_values, &expected_values, TOLERANCE);

    Ok(())
}

fn run_single_check_3d<M>(
    name: &str,
    shape: [usize; 3],
    model: M,
) -> Result<(), Box<dyn std::error::Error>>
where
    M: Fn(Tensor<B, 3>) -> Tensor<B, 3>,
{
    let shared_data = Path::new("../shared_data");
    let input_path = shared_data.join(format!("{name}_input.npy"));
    let expected_path = shared_data.join(format!("{name}_expected.npy"));

    if !input_path.exists() || !expected_path.exists() {
        return Err(format!(
            "Missing {name}_input.npy or {name}_expected.npy. Run python_exporter/export.py first."
        )
        .into());
    }

    let input_array = load_npy_3d(&input_path)?;
    let expected_array = load_npy_3d(&expected_path)?;

    if input_array.shape() != shape {
        return Err(format!(
            "{name}: unexpected input shape {:?}, expected {:?}",
            input_array.shape(),
            shape
        )
        .into());
    }

    if expected_array.shape() != shape {
        return Err(format!(
            "{name}: unexpected expected-output shape {:?}, expected {:?}",
            expected_array.shape(),
            shape
        )
        .into());
    }

    let device = Default::default();
    let input_values: Vec<f32> = input_array.iter().copied().collect();
    let expected_values: Vec<f32> = expected_array.iter().copied().collect();

    let input_tensor = Tensor::<B, 3>::from_data(TensorData::new(input_values, shape), &device);
    let output_tensor = model(input_tensor);

    let output_data = output_tensor.into_data();
    let output_values = output_data
        .as_slice::<f32>()
        .map_err(|_| "Failed to view Burn output tensor as f32 slice")?;

    assert_close(output_values, &expected_values, TOLERANCE);

    Ok(())
}

fn run_binpack_check() -> Result<(), Box<dyn std::error::Error>> {
    let shared_data = Path::new("../shared_data");

    let item_dims_path = shared_data.join("binpack_item_dims.npy");
    let item_features_path = shared_data.join("binpack_item_features.npy");
    let group_counts_path = shared_data.join("binpack_group_counts.npy");
    let item_mask_path = shared_data.join("binpack_item_mask.npy");
    let ems_dims_path = shared_data.join("binpack_ems_dims.npy");
    let ems_mask_path = shared_data.join("binpack_ems_mask.npy");
    let action_mask_path = shared_data.join("binpack_action_mask.npy");
    let expected_path = shared_data.join("binpack_expected.npy");

    let required_paths = [
        &item_dims_path,
        &item_features_path,
        &group_counts_path,
        &item_mask_path,
        &ems_dims_path,
        &ems_mask_path,
        &action_mask_path,
        &expected_path,
    ];

    for path in required_paths {
        if !path.exists() {
            return Err(format!(
                "Missing {}. Run python_exporter/export_binpack.py first.",
                path.display()
            )
            .into());
        }
    }

    let item_dims_array = load_npy_2d(&item_dims_path)?;
    let item_features_array = load_npy_2d(&item_features_path)?;
    let group_counts_array = load_npy_2d(&group_counts_path)?;
    let item_mask_array = load_npy_1d(&item_mask_path)?;
    let ems_dims_array = load_npy_2d(&ems_dims_path)?;
    let ems_mask_array = load_npy_1d(&ems_mask_path)?;
    let action_mask_array = load_npy_3d(&action_mask_path)?;
    let expected_array = load_npy_1d(&expected_path)?;

    if item_dims_array.shape() != BINPACK_ITEM_DIMS_SHAPE {
        return Err(format!(
            "binpack: unexpected item_dims shape {:?}, expected {:?}",
            item_dims_array.shape(),
            BINPACK_ITEM_DIMS_SHAPE
        )
        .into());
    }
    if item_features_array.shape() != BINPACK_ITEM_FEATURES_SHAPE {
        return Err(format!(
            "binpack: unexpected item_features shape {:?}, expected {:?}",
            item_features_array.shape(),
            BINPACK_ITEM_FEATURES_SHAPE
        )
        .into());
    }
    if group_counts_array.shape() != BINPACK_GROUP_COUNTS_SHAPE {
        return Err(format!(
            "binpack: unexpected group_counts shape {:?}, expected {:?}",
            group_counts_array.shape(),
            BINPACK_GROUP_COUNTS_SHAPE
        )
        .into());
    }
    if item_mask_array.shape() != BINPACK_ITEM_MASK_SHAPE {
        return Err(format!(
            "binpack: unexpected item_mask shape {:?}, expected {:?}",
            item_mask_array.shape(),
            BINPACK_ITEM_MASK_SHAPE
        )
        .into());
    }
    if ems_dims_array.shape() != BINPACK_EMS_DIMS_SHAPE {
        return Err(format!(
            "binpack: unexpected ems_dims shape {:?}, expected {:?}",
            ems_dims_array.shape(),
            BINPACK_EMS_DIMS_SHAPE
        )
        .into());
    }
    if ems_mask_array.shape() != BINPACK_EMS_MASK_SHAPE {
        return Err(format!(
            "binpack: unexpected ems_mask shape {:?}, expected {:?}",
            ems_mask_array.shape(),
            BINPACK_EMS_MASK_SHAPE
        )
        .into());
    }
    if action_mask_array.shape() != BINPACK_ACTION_MASK_SHAPE {
        return Err(format!(
            "binpack: unexpected action_mask shape {:?}, expected {:?}",
            action_mask_array.shape(),
            BINPACK_ACTION_MASK_SHAPE
        )
        .into());
    }
    if expected_array.shape() != BINPACK_OUTPUT_SHAPE {
        return Err(format!(
            "binpack: unexpected expected-output shape {:?}, expected {:?}",
            expected_array.shape(),
            BINPACK_OUTPUT_SHAPE
        )
        .into());
    }

    let device = Default::default();
    let model: binpack::Model<B> = binpack::Model::default();

    let item_dims = Tensor::<B, 2>::from_data(
        TensorData::new(
            item_dims_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_ITEM_DIMS_SHAPE,
        ),
        &device,
    );
    let item_features = Tensor::<B, 2>::from_data(
        TensorData::new(
            item_features_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_ITEM_FEATURES_SHAPE,
        ),
        &device,
    );
    let group_counts = Tensor::<B, 2>::from_data(
        TensorData::new(
            group_counts_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_GROUP_COUNTS_SHAPE,
        ),
        &device,
    );
    let item_mask = Tensor::<B, 1>::from_data(
        TensorData::new(
            item_mask_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_ITEM_MASK_SHAPE,
        ),
        &device,
    );
    let ems_dims = Tensor::<B, 2>::from_data(
        TensorData::new(
            ems_dims_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_EMS_DIMS_SHAPE,
        ),
        &device,
    );
    let ems_mask = Tensor::<B, 1>::from_data(
        TensorData::new(
            ems_mask_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_EMS_MASK_SHAPE,
        ),
        &device,
    );
    let action_mask = Tensor::<B, 3>::from_data(
        TensorData::new(
            action_mask_array.iter().copied().collect::<Vec<_>>(),
            BINPACK_ACTION_MASK_SHAPE,
        ),
        &device,
    );

    let output = model.forward(
        item_dims,
        item_features,
        group_counts,
        item_mask,
        ems_dims,
        ems_mask,
        action_mask,
    );
    let output_data = output.into_data();
    let output_values = output_data
        .as_slice::<f32>()
        .map_err(|_| "Failed to view Burn output tensor as f32 slice")?;

    let expected_values: Vec<f32> = expected_array.iter().copied().collect();
    assert_close(output_values, &expected_values, 1e-4);

    Ok(())
}

fn run_all_checks() -> Result<(), Box<dyn std::error::Error>> {
    let linear_model: linear_proj::Model<B> = linear_proj::Model::default();
    run_single_check(
        "linear_proj",
        LINEAR_PROJ_INPUT_SHAPE,
        LINEAR_PROJ_OUTPUT_SHAPE,
        |x| linear_model.forward(x),
    )?;

    let layer_norm_model: layer_norm::Model<B> = layer_norm::Model::default();
    run_single_check("layer_norm", LAYER_NORM_SHAPE, LAYER_NORM_SHAPE, |x| {
        layer_norm_model.forward(x)
    })?;

    let ffn_model: ffn::Model<B> = ffn::Model::default();
    run_single_check("ffn", FFN_SHAPE, FFN_SHAPE, |x| ffn_model.forward(x))?;

    let attention_model: attention::Model<B> = attention::Model::default();
    run_single_check_3d("attention", ATTENTION_SHAPE, |x| attention_model.forward(x))?;

    run_binpack_check()?;

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_all_checks()?;

    println!(
        "Convertibility tests passed for linear_proj, layer_norm, ffn, attention, and binpack."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_linear_projection_on_fixed_input() {
        let model: linear_proj::Model<B> = linear_proj::Model::default();
        run_single_check(
            "linear_proj",
            LINEAR_PROJ_INPUT_SHAPE,
            LINEAR_PROJ_OUTPUT_SHAPE,
            |x| model.forward(x),
        )
            .expect("linear_proj convertibility check failed");
    }

    #[test]
    fn compare_layer_norm_on_fixed_input() {
        let model: layer_norm::Model<B> = layer_norm::Model::default();
        run_single_check("layer_norm", LAYER_NORM_SHAPE, LAYER_NORM_SHAPE, |x| model.forward(x))
            .expect("layer_norm convertibility check failed");
    }

    #[test]
    fn compare_ffn_on_fixed_input() {
        let model: ffn::Model<B> = ffn::Model::default();
        run_single_check("ffn", FFN_SHAPE, FFN_SHAPE, |x| model.forward(x))
            .expect("ffn convertibility check failed");
    }

    #[test]
    fn compare_attention_on_fixed_input() {
        let model: attention::Model<B> = attention::Model::default();
        run_single_check_3d("attention", ATTENTION_SHAPE, |x| model.forward(x))
            .expect("attention convertibility check failed");
    }

    #[test]
    fn compare_binpack_on_fixed_inputs() {
        run_binpack_check().expect("binpack convertibility check failed");
    }
}
