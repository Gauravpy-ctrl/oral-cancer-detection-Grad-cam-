import tensorflow as tf
import numpy as np
import cv2

LAST_CONV_LAYER = "conv2d_3"


def make_gradcam_heatmap(img_array, model):

    # Create functional model from Sequential model
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = inputs

    conv_output = None

    for layer in model.layers:
        x = layer(x)
        if layer.name == LAST_CONV_LAYER:
            conv_output = x

    outputs = x

    grad_model = tf.keras.Model(inputs, [conv_output, outputs])

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(img_array)

        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.matmul(conv_outputs, pooled_grads[..., tf.newaxis])

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap /= tf.reduce_max(heatmap)

    return heatmap.numpy()


def overlay_heatmap(original_path, heatmap, output_path):

    img = cv2.imread(original_path)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    cv2.imwrite(output_path, superimposed_img)

    return output_path
