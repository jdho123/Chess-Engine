# pylint: disable=no-member
import tensorflow as tf
import numpy as np
import argparse
import yaml

# pylint: disable=unused-import
from train.model import SparseAccumulator, PerspectiveMerge, BucketedDense
from quantize.export_header import export_weights, export_constants_to_header
from quantize.quantize import quantize


def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    QA = config["QA"]
    QB = config["QB"]
    QO = config["weight_out_scale"] * config["output_scale"] / QA

    model = tf.keras.models.load_model(config["model_path"])

    sparse_acc = next(l for l in model.layers if isinstance(l, SparseAccumulator))
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    bucketed = next(l for l in model.layers if isinstance(l, BucketedDense))
    hidden_dense = dense_layers[0]
    output_dense = dense_layers[1]

    acc_w = sparse_acc.embedding.get_weights()[0]
    acc_b = sparse_acc.bias.numpy()

    hidden_w, hidden_b = hidden_dense.get_weights()

    bucket_w = bucketed.kernel.numpy()
    bucket_b = bucketed.bias.numpy()

    out_w, out_b = output_dense.get_weights()

    arrays_dict = {
        "ACCUMULATOR_WEIGHTS": quantize(acc_w, QA, np.int16),
        "ACCUMULATOR_BIAS": quantize(acc_b, QA, np.int16),
        "HIDDEN_WEIGHTS": quantize(hidden_w.transpose(), QB, np.int8),
        "HIDDEN_BIAS": quantize(hidden_b, QA * QB, np.int32),
        "BUCKETED_WEIGHTS": quantize(bucket_w.transpose(0, 2, 1), QB, np.int8),
        "BUCKETED_BIAS": quantize(bucket_b, QA * QB, np.int32),
        "OUTPUT_WEIGHTS": quantize(out_w.transpose(), QO, np.int8),
        "OUTPUT_BIAS": quantize(out_b, QA * QO, np.int32),
    }

    export_weights(
        config["header_output_path"],
        config["cpp_output_path"],
        config["header_template_path"],
        config["cpp_template_path"],
        arrays_dict,
    )

    constants_dict = {
        "NUM_BUCKETS": 8,
        "MAX_MATERIAL": 78,
        "MIN_MATERIAL": 0,
        "SCALE_SHIFT_BITS": 6,
        "MATE_VALUE": config["mate_value"],
        "OUTPUT_SCALE": config["weight_out_scale"],
    }

    export_constants_to_header(
        config["constants_output_path"],
        config["constants_template_path"],
        constants_dict,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize a chess evaluation model.")
    parser.add_argument(
        "--config",
        type=str,
        default="model/config.yaml",
        help="Path to the configuration file.",
    )
    args = parser.parse_args()

    main(args.config)
