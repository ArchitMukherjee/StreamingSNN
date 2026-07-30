# model/make_sine_model.py
import numpy as np
import tensorflow as tf
from tensorflow import keras

# 1) Toy dataset: x in [-pi, pi], y = sin(x)
rng = np.random.default_rng(0)
x = rng.uniform(-np.pi, np.pi, size=(2000, 1)).astype(np.float32)
y = np.sin(x).astype(np.float32)

# 2) "Simple linear" model: y = w*x + b (no activation)
model = keras.Sequential([
    keras.layers.Input(shape=(1,), dtype=tf.float32),
    keras.layers.Dense(1, activation=None)   # single linear unit
])
model.compile(optimizer="adam", loss="mse")
model.fit(x, y, epochs=200, batch_size=64, verbose=0)

# 3) Convert to TFLite (float32)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# 4) Save
with open("sine_linear.tflite", "wb") as f:
    f.write(tflite_model)

print("Wrote model to sine_linear.tflite")
