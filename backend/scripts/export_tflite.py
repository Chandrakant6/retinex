"""
Convert a trained Keras checkpoint into the two files the LiteRT backend needs:

  checkpoints/model.tflite       outputs: class probabilities AND last-conv feature maps
  checkpoints/head_weights.npz   Dense weights used to compute Grad-CAM in numpy

Run this on a machine with TensorFlow (not needed on the server):
    python scripts/export_tflite.py --src checkpoints/model.keras
"""
import argparse
import os

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "..", "checkpoints")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(CKPT, "model.keras"))
    ap.add_argument("--out-dir", default=CKPT)
    args = ap.parse_args()

    L = tf.keras.layers
    model = tf.keras.models.load_model(args.src, compile=False)
    layers = model.layers
    last_conv = max(i for i, l in enumerate(layers) if isinstance(l, L.Conv2D))
    tail = [type(l) for l in layers[last_conv + 1:]]
    expected = [L.MaxPooling2D, L.Flatten, L.Dense, L.Dropout, L.Dense]
    if tail != expected:
        raise SystemExit(
            "Unsupported head after the last Conv2D.\n"
            f"  expected {[c.__name__ for c in expected]}\n  found    {[c.__name__ for c in tail]}\n"
            "gradcam.py hard-codes this head; extend it before exporting this model."
        )
    if layers[-1].activation.__name__ != "softmax" or layers[last_conv].activation.__name__ != "relu":
        raise SystemExit("Expected a ReLU last conv and a softmax output layer.")

    # Re-wire the layers on a fresh Input so we can tap the last conv output
    # (a loaded Sequential model has no per-layer graph outputs to read).
    inp = tf.keras.Input(shape=model.input_shape[1:])
    h = inp
    for i, layer in enumerate(layers):
        h = layer(h)
        if i == last_conv:
            feats = h
    two_out = tf.keras.Model(inp, [h, feats])
    tflite = tf.lite.TFLiteConverter.from_keras_model(two_out).convert()
    os.makedirs(args.out_dir, exist_ok=True)
    tflite_path = os.path.join(args.out_dir, "model.tflite")
    open(tflite_path, "wb").write(tflite)

    d1, d2 = [l for l in layers if isinstance(l, L.Dense)]
    npz_path = os.path.join(args.out_dir, "head_weights.npz")
    np.savez(npz_path, W1=d1.kernel.numpy(), b1=d1.bias.numpy(), W2=d2.kernel.numpy(), b2=d2.bias.numpy())
    print(f"wrote {tflite_path} ({len(tflite) / 1e6:.1f} MB) and {npz_path}")


if __name__ == "__main__":
    main()
