import numpy as np
from ai_edge_litert.interpreter import Interpreter

interpreter = tf.lite.Interpreter(
    model_path="checkpoints/model.tflite"
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

x = np.random.rand(1, 224, 224, 3).astype(np.float32)

interpreter.set_tensor(input_details[0]["index"], x)
interpreter.invoke()

prediction = interpreter.get_tensor(output_details[0]["index"])

print("Prediction:", prediction)
print("Sum:", prediction.sum())

print("Input:", interpreter.get_input_details())
print("Output:", interpreter.get_output_details())
