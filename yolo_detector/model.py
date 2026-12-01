"""YOLOv3 model architecture implemented in TensorFlow/Keras."""

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Add,
    Concatenate,
    Conv2D,
    Input,
    Lambda,
    LeakyReLU,
    UpSampling2D,
    ZeroPadding2D,
)
from tensorflow.keras.regularizers import l2

from .config import YOLO_ANCHOR_MASKS, YOLO_ANCHORS


class BatchNormalization(tf.keras.layers.BatchNormalization):
    """BatchNormalization layer that respects frozen/inference state."""

    def call(self, x, training=False):
        if training is None:
            training = False
        if isinstance(training, bool):
            final_training_state = training and self.trainable
        else:
            final_training_state = tf.logical_and(training, self.trainable)
        return super().call(x, training=final_training_state)


def DarknetConv(x, filters, size, strides=1, batch_norm=True):
    """Convolutional block used throughout Darknet-53 and YOLOv3."""
    if strides == 1:
        padding = "same"
    else:
        x = ZeroPadding2D(((1, 0), (1, 0)))(x)
        padding = "valid"

    x = Conv2D(
        filters=filters,
        kernel_size=size,
        strides=strides,
        padding=padding,
        use_bias=not batch_norm,
        kernel_regularizer=l2(0.0005),
    )(x)

    if batch_norm:
        x = BatchNormalization()(x)
        x = LeakyReLU(negative_slope=0.1)(x)
    return x


def DarknetResidual(x, filters):
    """Residual block with 1x1 bottleneck followed by 3x3 convolution."""
    prev = x
    x = DarknetConv(x, filters // 2, 1)
    x = DarknetConv(x, filters, 3)
    return Add()([prev, x])


def DarknetBlock(x, filters, blocks):
    """Downsampling conv followed by `blocks` residual blocks."""
    x = DarknetConv(x, filters, 3, strides=2)
    for _ in range(blocks):
        x = DarknetResidual(x, filters)
    return x


def Darknet(name=None):
    """Darknet-53 backbone returning 3 multi-scale feature maps."""
    x = inputs = Input([None, None, 3])
    x = DarknetConv(x, 32, 3)
    x = DarknetBlock(x, 64, 1)
    x = DarknetBlock(x, 128, 2)
    x = x_36 = DarknetBlock(x, 256, 8)
    x = x_61 = DarknetBlock(x, 512, 8)
    x = DarknetBlock(x, 1024, 4)
    return Model(inputs, (x_36, x_61, x), name=name)


def YoloConv(x_in, filters, name=None):
    """YOLOv3 detection neck convolutional block (with optional upsample + skip)."""
    if isinstance(x_in, tuple):
        inputs = Input(x_in[0].shape[1:]), Input(x_in[1].shape[1:])
        x, x_skip = inputs
        x = DarknetConv(x, filters, 1)
        x = UpSampling2D(2)(x)
        x = Concatenate()([x, x_skip])
    else:
        x = inputs = Input(x_in.shape[1:])

    x = DarknetConv(x, filters, 1)
    x = DarknetConv(x, filters * 2, 3)
    x = DarknetConv(x, filters, 1)
    x = DarknetConv(x, filters * 2, 3)
    x = DarknetConv(x, filters, 1)
    return Model(inputs, x, name=name)(x_in)


def YoloOutput(x_in, filters, anchors, classes, name=None):
    """YOLOv3 detection head outputting reshaped predictions."""
    x = inputs = Input(x_in.shape[1:])
    x = DarknetConv(x, filters * 2, 3)
    x = DarknetConv(x, anchors * (classes + 5), 1, batch_norm=False)
    x = Lambda(
        lambda t: tf.reshape(
            t, (-1, tf.shape(t)[1], tf.shape(t)[2], anchors, classes + 5)
        )
    )(x)
    return Model(inputs, x, name=name)(x_in)


def yolo_boxes(pred, anchors, classes):
    """Decode raw YOLO predictions into [y1, x1, y2, x2] boxes, objectness, and class probs."""
    grid_size = tf.shape(pred)[1]
    box_xy, box_wh, objectness, class_probs = tf.split(
        pred, (2, 2, 1, classes), axis=-1
    )
    box_xy = tf.sigmoid(box_xy)
    objectness = tf.sigmoid(objectness)
    class_probs = tf.sigmoid(class_probs)
    pred_box = tf.concat((box_xy, box_wh), axis=-1)

    grid = tf.meshgrid(tf.range(grid_size), tf.range(grid_size))
    grid = tf.expand_dims(tf.stack(grid, axis=-1), axis=2)

    box_xy = (box_xy + tf.cast(grid, tf.float32)) / tf.cast(grid_size, tf.float32)
    box_wh = tf.exp(box_wh) * anchors

    box_x1y1 = box_xy - box_wh / 2
    box_x2y2 = box_xy + box_wh / 2

    y1 = box_x1y1[..., 1:2]
    x1 = box_x1y1[..., 0:1]
    y2 = box_x2y2[..., 1:2]
    x2 = box_x2y2[..., 0:1]
    bbox = tf.concat([y1, x1, y2, x2], axis=-1)

    return bbox, objectness, class_probs, pred_box


def yolo_nms(outputs, anchors, masks, classes):
    """Apply combined non-max suppression across all 3 YOLO scales."""
    b, c, t = [], [], []
    for o in outputs:
        b.append(tf.reshape(o[0], (tf.shape(o[0])[0], -1, tf.shape(o[0])[-1])))
        c.append(tf.reshape(o[1], (tf.shape(o[1])[0], -1, tf.shape(o[1])[-1])))
        t.append(tf.reshape(o[2], (tf.shape(o[2])[0], -1, tf.shape(o[2])[-1])))

    bbox = tf.concat(b, axis=1)
    confidence = tf.concat(c, axis=1)
    class_probs = tf.concat(t, axis=1)
    scores = confidence * class_probs

    boxes, scores, classes, valid_detections = tf.image.combined_non_max_suppression(
        boxes=tf.reshape(bbox, (tf.shape(bbox)[0], -1, 1, 4)),
        scores=tf.reshape(
            scores, (tf.shape(scores)[0], -1, tf.shape(scores)[-1])
        ),
        max_output_size_per_class=100,
        max_total_size=100,
        iou_threshold=0.5,
        score_threshold=0.5,
    )
    return boxes, scores, classes, valid_detections


def YoloV3(
    size=None,
    channels=3,
    anchors=YOLO_ANCHORS,
    masks=YOLO_ANCHOR_MASKS,
    classes=80,
    training=False,
):
    """Build the full YOLOv3 model."""
    x = inputs = Input([size, size, channels])
    x_36, x_61, x = Darknet(name="yolo_darknet")(x)

    x = YoloConv(x, 512, name="yolo_conv_0")
    output_0 = YoloOutput(x, 512, len(masks[0]), classes, name="yolo_output_0")

    x = YoloConv((x, x_61), 256, name="yolo_conv_1")
    output_1 = YoloOutput(x, 256, len(masks[1]), classes, name="yolo_output_1")

    x = YoloConv((x, x_36), 128, name="yolo_conv_2")
    output_2 = YoloOutput(x, 128, len(masks[2]), classes, name="yolo_output_2")

    if training:
        return Model(inputs, (output_0, output_1, output_2), name="yolov3")

    boxes_0 = Lambda(
        lambda t: yolo_boxes(t, anchors[masks[0]], classes), name="yolo_boxes_0"
    )(output_0)
    boxes_1 = Lambda(
        lambda t: yolo_boxes(t, anchors[masks[1]], classes), name="yolo_boxes_1"
    )(output_1)
    boxes_2 = Lambda(
        lambda t: yolo_boxes(t, anchors[masks[2]], classes), name="yolo_boxes_2"
    )(output_2)

    outputs = Lambda(
        lambda t: yolo_nms(t, anchors, masks, classes), name="yolo_nms"
    )((boxes_0[:3], boxes_1[:3], boxes_2[:3]))

    return Model(inputs, outputs, name="yolov3")
