import numpy as np
import tensorflow as tf
from tensorflow import keras

# Generate dataset
angles = np.random.uniform(low=-np.pi, high=np.pi, size=(1000, 1))
sines = np.sin(angles)

# Create a simple neural network model
model = keras.Sequential([
    keras.layers.Dense(1, input_shape=(1,))
])

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(angles, sines, epochs=100, verbose=0)

# Save the model
model.save('sine_model.h5')