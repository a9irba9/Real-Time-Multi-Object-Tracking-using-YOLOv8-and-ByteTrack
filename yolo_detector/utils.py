"""Utility functions for YOLOv3 weights loading, preprocessing, and IoU."""

import os
import urllib.request

import numpy as np
import tensorflow as tf

from .config import YOLOV3_LAYER_LIST, YOLOV3_WEIGHTS_URL


def download_weights(dest_path="weights/yolov3.weights", url=YOLOV3_WEIGHTS_URL):
    """Download pretrained Darknet YOLOv3 weights if not already present."""
    if os.path.exists(dest_path):
        return dest_path

    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    print(f"Downloading YOLOv3 weights from {url} to {dest_path}...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out_file.write(chunk)
    print("Download complete.")
    return dest_path


def load_darknet_weights(model, weights_file):
    """Load Darknet binary weights into a Keras YOLOv3 model."""
    with open(weights_file, "rb") as wf:
        _major, _minor, _revision, _seen, _ = np.fromfile(
            wf, dtype=np.int32, count=5
        )

        for layer_name in YOLOV3_LAYER_LIST:
            sub_model = model.get_layer(layer_name)
            for i, layer in enumerate(sub_model.layers):
                if not layer.name.startswith("conv2d"):
                    continue

                batch_norm = None
                if i + 1 < len(sub_model.layers) and sub_model.layers[
                    i + 1
                ].name.startswith("batch_norm"):
                    batch_norm = sub_model.layers[i + 1]

                filters = layer.filters
                size = layer.kernel_size[0]
                in_dim = layer.input.shape[-1]

                if batch_norm is None:
                    conv_bias = np.fromfile(wf, dtype=np.float32, count=filters)
                else:
                    bn_weights = np.fromfile(wf, dtype=np.float32, count=4 * filters)
                    bn_weights = bn_weights.reshape((4, filters))[[1, 0, 2, 3]]

                conv_shape = (filters, in_dim, size, size)
                conv_weights = np.fromfile(
                    wf, dtype=np.float32, count=np.prod(conv_shape)
                )
                conv_weights = conv_weights.reshape(conv_shape).transpose([2, 3, 1, 0])

                if batch_norm is None:
                    layer.set_weights([conv_weights, conv_bias])
                else:
                    layer.set_weights([conv_weights])
                    batch_norm.set_weights(bn_weights)

        remaining = wf.read()
        assert len(remaining) == 0, "Failed to read all data from weights file."


def transform_images(x, size):
    """Resize and normalize image tensor to [0, 1]."""
    x = tf.image.resize(x, (size, size))
    x = x / 255.0
    return x


def broadcast_iou(box_1, box_2):
    """Compute pairwise IoU between two sets of boxes [x1, y1, x2, y2]."""
    box_1 = tf.expand_dims(box_1, -2)
    box_2 = tf.expand_dims(box_2, 0)
    new_shape = tf.broadcast_dynamic_shape(tf.shape(box_1), tf.shape(box_2))
    box_1 = tf.broadcast_to(box_1, new_shape)
    box_2 = tf.broadcast_to(box_2, new_shape)

    int_w = tf.maximum(
        tf.minimum(box_1[..., 2], box_2[..., 2])
        - tf.maximum(box_1[..., 0], box_2[..., 0]),
        0,
    )
    int_h = tf.maximum(
        tf.minimum(box_1[..., 3], box_2[..., 3])
        - tf.maximum(box_1[..., 1], box_2[..., 1]),
        0,
    )
    int_area = int_w * int_h

    box_1_area = (box_1[..., 2] - box_1[..., 0]) * (box_1[..., 3] - box_1[..., 1])
    box_2_area = (box_2[..., 2] - box_2[..., 0]) * (box_2[..., 3] - box_2[..., 1])
    return int_area / (box_1_area + box_2_area - int_area)
