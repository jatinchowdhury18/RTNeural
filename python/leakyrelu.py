import numpy as np
import warnings
warnings.filterwarnings("ignore")
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from model_utils import save_model

# Requires Keras 3 (TensorFlow >= 2.16), which provides keras.layers.LeakyReLU(negative_slope=...)
# and the 'leaky_relu' activation function.

# construct TensorFlow model, using a different negative slope for each leaky ReLU
model = keras.Sequential()
model.add(keras.layers.InputLayer([1]))
model.add(keras.layers.Dense(8, kernel_initializer='random_normal', bias_initializer='random_normal'))
model.add(keras.layers.LeakyReLU()) # Keras' default slope (0.3)
model.add(keras.layers.Dense(8, kernel_initializer='orthogonal', bias_initializer='random_normal'))
model.add(keras.layers.LeakyReLU(negative_slope=0.1))
model.add(keras.layers.Dense(8, activation='leaky_relu', kernel_initializer='orthogonal', bias_initializer='random_normal')) # default slope of keras.activations.leaky_relu (0.2)
model.add(keras.layers.Dense(1, kernel_initializer='orthogonal'))

# construct signals
N = 100
x = 2 * np.sin(np.arange(N) * np.pi * 0.1)
y = model(x.reshape(-1, 1))
y = y.numpy()

# plot signals
plt.figure()
plt.plot(x)
plt.plot(y, '--')
plt.ylim(-0.1, 0.1)
plt.savefig('python/leakyrelu.png')

# save signals
np.savetxt('test_data/leakyrelu_x_python.csv', x, delimiter=',')
np.savetxt('test_data/leakyrelu_y_python.csv', y, delimiter=',')

save_model(model, 'models/leakyrelu.json')
