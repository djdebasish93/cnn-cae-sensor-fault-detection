# -------------------------------------------------------------------------
# Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
# "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
# Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
# If you use this code, please cite the paper above. (MIT License)
# -------------------------------------------------------------------------
from keras.optimizers import adam
from keras.models import Sequential
from keras.layers import LSTM
from keras.layers import Dense
from keras.layers import TimeDistributed
from keras.layers import Bidirectional
from keras.layers import SimpleRNN
from scipy import io
import numpy as np
import matplotlib.pyplot as plt


# define problem properties
data = io.loadmat('DataSet_2D.mat')
data = data['Data2D']
X = data[:,[0,1,2,3,5,6,7,8,9]]
y = data[:,4]
n_sensors = X.shape[1]
n_timesteps = X.shape[0]

n_train_time = np.int(np.floor(0.8*n_timesteps))
n_test_time = n_timesteps - n_train_time

# Train and test data
train_X = X[0:n_train_time, :]
test_X = X[n_train_time:n_timesteps,:]
train_y = np.array([y[0:n_train_time,]]).T
test_y = y[n_train_time:n_timesteps,]

# Normalisation
train_X_mean = np.mean(train_X, axis=0)
train_X_std = np.std(train_X, axis=0)
train_y_mean = np.mean(train_y, axis=0)
train_y_std = np.std(train_y, axis=0)

train_X_normalised = (train_X - train_X_mean)/train_X_std
train_y_normalised = (train_y - train_y_mean)/train_y_std

test_X_normalised = (test_X - train_X_mean)/train_X_std
test_y_normalised = (test_y - train_y_mean)/train_y_std

# define Bidirectional LSTM
model = Sequential()
history = model.add(Bidirectional(SimpleRNN(50, activation='tanh', return_sequences=True), input_shape=(n_train_time, n_sensors)))
model.add(TimeDistributed(Dense(1, activation='linear')))
#adam_opt = adam(learning_rate=1e-3, beta_1=0.9, beta_2=0.999, amsgrad=False)
adam_opt = adam(lr=1e-3, beta_1=0.9, beta_2=0.999, amsgrad=False)
model.compile(loss='mean_squared_error', optimizer=adam_opt, metrics=['mae'])
model.summary()

# Fit the model and make predictions
model.fit(np.expand_dims(train_X_normalised, axis=0), np.expand_dims(train_y_normalised, axis=0), epochs=200, batch_size=100, verbose=1)
test_X_normalised = np.vstack((test_X_normalised, np.zeros((n_train_time-n_test_time, n_sensors))))
test_y_normalised = np.hstack((np.array([test_y_normalised]), np.zeros((1, n_train_time-n_test_time))))
y_hat = model.predict(np.expand_dims(test_X_normalised, axis=0))
y_hat_train = model.predict(np.expand_dims(train_X_normalised, axis=0))


# Plots 
n = np.arange(100,200)
plt.figure(figsize=(20, 10)) 
plt.plot(n, np.squeeze(y_hat_train)[n], n, np.squeeze(train_y_normalised)[n], 'o')
plt.title('Training Data')
plt.xlabel('Timestep')
plt.ylabel('Output of sensor 5')


plt.figure(figsize=(20, 10)) 
plt.plot(n, np.squeeze(y_hat)[n], n, np.squeeze(test_y_normalised)[n], 'o')
plt.title('Test Data')
plt.xlabel('Timestep')
plt.ylabel('Output of sensor 5')

# Get error metrics
error_train = np.squeeze(train_y_normalised) - np.squeeze(y_hat_train)
error_test = np.squeeze(test_y_normalised)[0:n_test_time] - np.squeeze(y_hat)[0:n_test_time]
train_error_metric = (np.linalg.norm(error_train)/np.linalg.norm(train_y_normalised))**2
error_metric = (np.linalg.norm(error_test)/np.linalg.norm(test_y_normalised))**2
print('Training error metric: %f' %(train_error_metric))
print('Test error metric: %f' %(error_metric))

# Save results
matFile = {}
matFile['num_epochs'] = 200
#matFile['Y_e'] = Y_e
matFile['train_X_normalised'] = train_X_normalised
matFile['test_X_normalised'] = test_X_normalised
matFile['train_y_normalised'] = train_y_normalised
matFile['test_y_normalised'] = test_y_normalised
matFile['error_metric'] = error_metric
matFile['train_error_metric'] = train_error_metric
matFile['y_test_pred'] = y_hat
matFile['y_train_pred'] = y_hat_train
io.savemat("trainedData_brnn_rnn.mat", matFile)