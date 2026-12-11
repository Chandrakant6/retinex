"""
Checks that the numpy Grad-CAM matches TensorFlow's GradientTape on the same
network, end to end through export_tflite.py and the LiteRT backend.

Needs TensorFlow (dev machine only):  python test_gradcam.py [image.jpg]
"""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
import tensorflow as tf

import gradcam
import ml_model
import model_def

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp()
tf.keras.utils.set_random_seed(0)

# Briefly train on noise so ReLUs are active and logits are not near-uniform.
model = model_def.build_model()
xs = np.random.rand(64, 224, 224, 3).astype("float32")
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
model.fit(xs, np.random.randint(0, 5, 64), epochs=2, verbose=0)
model.save(os.path.join(tmp, "model.keras"))
subprocess.run([sys.executable, os.path.join(HERE, "scripts", "export_tflite.py"),
                "--src", os.path.join(tmp, "model.keras"), "--out-dir", tmp], check=True)

# --- reference Grad-CAM from TensorFlow (gradient of the class LOGIT) -------
L = tf.keras.layers
last = [l for l in model.layers if isinstance(l, L.Conv2D)][-1]
conv_model = tf.keras.Model(model.inputs, last.output)
pool, flat, d1, _, d2 = model.layers[model.layers.index(last) + 1:]
x = np.random.rand(1, 224, 224, 3).astype("float32")
with tf.GradientTape() as tape:
    A = conv_model(x)
    tape.watch(A)
    z = tf.matmul(d1(flat(pool(A))), d2.kernel) + d2.bias
    cls = int(tf.argmax(z[0]))
    score = z[0, cls]
g = tape.gradient(score, A)
ref = tf.maximum(tf.reduce_sum(A[0] * tf.reduce_mean(g, axis=(0, 1, 2)), axis=-1), 0).numpy()
ref = ref / (ref.max() + 1e-8)

# --- numpy Grad-CAM from the exported LiteRT model ---------------------------
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path=os.path.join(tmp, "model.tflite")); it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], x); it.invoke()
outs = {len(d["shape"]): it.get_tensor(d["index"])[0] for d in it.get_output_details()}
head = gradcam.GradCamHead(os.path.join(tmp, "head_weights.npz"))
mine = head.cam(outs[4], cls)

print("keras vs LiteRT probabilities, max abs diff:", np.abs(model(x).numpy()[0] - outs[2]).max())
print("keras vs numpy logits, max abs diff:       ", np.abs(z.numpy()[0] - head.logits(outs[4])).max())
print("Grad-CAM max abs diff:", np.abs(ref - mine).max(), "| correlation:", np.corrcoef(ref.ravel(), mine.ravel())[0, 1])
assert np.abs(ref - mine).max() < 1e-2, "Grad-CAM mismatch"

# --- whole backend path on a real image --------------------------------------
img = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(HERE, "..", "samples", "*.*")))[0]
ml_model.CHECKPOINT_PATH = os.path.join(tmp, "model.tflite")
ml_model.init_model()
assert ml_model.USE_TFLITE and ml_model.USE_GRADCAM
res = ml_model.predict(img, img, tmp)
print("predict():", res["icdr_label"], "| gradcam:", res["gradcam_path"], "| overlap:", res["evidence"]["cam_lesion_overlap_pct"])
assert res["gradcam_path"] and os.path.exists(res["gradcam_path"])
print("OK")
