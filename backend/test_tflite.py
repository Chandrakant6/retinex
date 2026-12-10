

import tensorflow as tf

MODEL = "checkpoints/model.keras"
OUTPUT = "checkpoints/model.tflite"

print("Loading model...")
model = tf.keras.models.load_model(MODEL)

print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(OUTPUT, "wb") as f:
    f.write(tflite_model)

print(f"Done: {OUTPUT}")
print(f"Size: {len(tflite_model) / (1024 * 1024):.2f} MB")
