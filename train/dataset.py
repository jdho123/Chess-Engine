from collections.abc import Callable
import tensorflow as tf
import numpy as np
import random
import glob
import os

COMPRESSION_EXT = {"GZIP": ".tfrecord.gz", "ZLIB": ".tfrecord.zlib", "": ".tfrecord"}

FEATURE_DESCRIPTION = {
    "white": tf.io.FixedLenFeature([], tf.string),
    "black": tf.io.FixedLenFeature([], tf.string),
    "material_value": tf.io.FixedLenFeature([], tf.string),
    "turn": tf.io.FixedLenFeature([], tf.string),
    "score": tf.io.FixedLenFeature([], tf.string),
}


def parse_tfrecord_fn(example_protos: tf.Tensor):
    parsed = tf.io.parse_example(example_protos, FEATURE_DESCRIPTION)

    white = tf.io.decode_raw(parsed["white"], tf.uint16)
    black = tf.io.decode_raw(parsed["black"], tf.uint16)
    material_value = tf.io.decode_raw(parsed["material_value"], tf.uint16)
    turn = tf.io.decode_raw(parsed["turn"], tf.uint8)
    score = tf.io.decode_raw(parsed["score"], tf.float32)

    white = tf.reshape(white, (-1, 32))
    black = tf.reshape(black, (-1, 32))
    material_value = tf.reshape(material_value, (-1, 1))
    turn = tf.reshape(turn, (-1, 1))
    score = tf.reshape(score, (-1, 1))

    return {
        "white": white,
        "black": black,
        "material_value": material_value,
        "turn": turn,
    }, score


def _compute_target_histogram(
    shards: list[str], compression_type: str, n_bins: int, block_length: int
) -> tuple[np.ndarray, np.ndarray]:
    sample_shards = shards[:2]
    ds = tf.data.Dataset.from_tensor_slices(sample_shards)
    ds = ds.interleave(
        lambda f: tf.data.TFRecordDataset(f, compression_type=compression_type),
        cycle_length=tf.data.AUTOTUNE,
        num_parallel_calls=tf.data.AUTOTUNE,
        block_length=block_length,
    )
    ds = ds.take(100_000)
    ds = ds.batch(4096)
    ds = ds.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)

    all_scores = []
    for _, scores in ds:
        all_scores.extend(scores.numpy().ravel())
    all_scores = np.array(all_scores)

    counts, bin_edges = np.histogram(all_scores, bins=n_bins, range=(0.0, 1.0))
    return bin_edges, counts


def _inverse_freq_weights(
    counts: np.ndarray,
    clip_range: tuple[float, float],
) -> np.ndarray:
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    weights = np.clip(weights, *clip_range)
    return weights.astype(np.float32)


def _make_weight_fn(
    bin_edges: np.ndarray,
    bin_weights: np.ndarray,
):
    edges = tf.constant(bin_edges)
    weights = tf.constant(bin_weights)

    @tf.function
    def weight_fn(features, score):
        score_flat = tf.reshape(score, (-1,))
        idx = tf.searchsorted(edges, score_flat, side="right") - 1
        idx = tf.clip_by_value(idx, 0, tf.shape(weights)[0] - 1)
        w = tf.gather(weights, idx)
        w = tf.reshape(w, (-1, 1))
        return features, score, w

    return weight_fn


def create_dataset(
    data_dir: str,
    batch_size: int,
    test_split: float,
    block_length: int,
    shuffle_buffer: int,
    label_weights: bool,
    num_weight_bins: int = 50,
    min_weight: float = 0.1,
    max_weight: float = 5.0,
    seed: int = 42,
    compression_type: str = "GZIP",
) -> tf.data.Dataset:
    ext = COMPRESSION_EXT[compression_type]
    file_pattern = os.path.join(data_dir, f"*{ext}")
    shards = sorted(glob.glob(file_pattern))

    if not shards:
        raise FileNotFoundError(
            f"No TFRecord files found in '{data_dir}' matching pattern '*{ext}'"
        )

    random.seed(seed)
    random.shuffle(shards)

    num_files = len(shards)
    num_test_files = int(num_files * test_split)

    if num_test_files == 0 and num_files > 1:
        num_test_files = 1

    options = tf.io.TFRecordOptions(compression_type=compression_type)
    approx_shard_samples = sum(
        1 for _ in tf.compat.v1.io.tf_record_iterator(shards[0], options=options)
    )
    approx_train_samples = approx_shard_samples * (num_files - num_test_files)
    approx_test_samples = approx_shard_samples * num_test_files

    test_files = shards[:num_test_files]
    train_files = shards[num_test_files:]

    if label_weights:
        bin_edges, counts = _compute_target_histogram(
            train_files, compression_type, num_weight_bins, block_length
        )
        bin_weights = _inverse_freq_weights(counts, (min_weight, max_weight))
        weight_fn = _make_weight_fn(bin_edges, bin_weights)
    else:
        weight_fn = None

    def _build_pipeline(
        file_list: list[str],
        is_training: bool = True,
        weight_fn: Callable | None = None,
    ) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices(file_list)

        if is_training:
            dataset = dataset.shuffle(len(file_list), seed=seed)

        dataset = dataset.interleave(
            lambda f: tf.data.TFRecordDataset(f, compression_type=compression_type),
            cycle_length=tf.data.AUTOTUNE,
            num_parallel_calls=tf.data.AUTOTUNE,
            block_length=block_length,
            deterministic=not is_training,
        )

        if is_training:
            dataset = dataset.shuffle(buffer_size=shuffle_buffer, seed=seed)
            dataset = dataset.repeat()

        dataset = dataset.batch(batch_size, drop_remainder=True)

        dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)

        if weight_fn is not None:
            dataset = dataset.map(weight_fn, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    train_dataset = _build_pipeline(train_files, is_training=True, weight_fn=weight_fn)
    test_dataset = _build_pipeline(test_files, is_training=False, weight_fn=None)

    return (approx_train_samples, train_dataset), (approx_test_samples, test_dataset)
