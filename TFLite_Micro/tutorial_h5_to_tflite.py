import tensorflow as tf

# Path to your saved Keras model
keras_model_path = "sine_model.h5"

# Path to save the TFLite model
tflite_model_path = "sine_model.tflite"

# Load the Keras model
model = tf.keras.models.load_model(keras_model_path)

# Convert the model to TensorFlow Lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the converted model
with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

print(f"TFLite model saved successfully as: {tflite_model_path}")
