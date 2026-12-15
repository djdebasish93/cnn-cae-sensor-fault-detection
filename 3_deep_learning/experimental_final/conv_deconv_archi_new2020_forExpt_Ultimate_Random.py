# -------------------------------------------------------------------------
# Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
# "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
# Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
# If you use this code, please cite the paper above. (MIT License)
# -------------------------------------------------------------------------
"""
Created on Fri Nov 29 08:30:18 2019

@author: Debasish Jana
"""

# Type of sensor fault type         # Status
#sensor_fault_type = 'Missing'        # done
#sensor_fault_type = 'Trend'        # done
#sensor_fault_type = 'Jump'         # done
sensor_fault_type = 'Random'       # redo


from datetime import date
now = date.today()
date_time = now.strftime("%m_%d")
import numpy as np
import keras 
import scipy.io
from keras.layers import Dense
import tensorflow as tf
import matplotlib.pyplot as plt


# plot formatting
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['figure.figsize'] = [5, 3]
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 1200
plt.rcParams["font.family"] = "Times New Roman"
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

# start timing
import time
start_time = time.time() 

# Store the test accuracy after every epoch
class TestAccuracyHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.test_loss = []

    def on_epoch_end(self, batch, logs={}):
#        Why is test loss getting twice
        test_loss = self.model.evaluate(test_X, test_Y, verbose=0)
#        print(test_loss)
#        loss = self.model.history['loss']
#        val_loss = self.model.history['val_loss']
        self.test_loss.append(test_loss)
#        print(self.test_loss)
        n=np.size(self.test_loss)
        plt.figure()
#        plt.plot(np.arange(n),test_loss,np.arange(n),loss,np.arange(n),val_loss)
        plt.plot(np.arange(n), self.test_loss)
#        plt.pause(0.05)
        plt.show()
        

# Import Data
#Data = scipy.io.loadmat('ExptDataSet_3Mar.mat')
#Data = scipy.io.loadmat('ExptDataForDLTrain_4Mar_normalized.mat')
#Data = scipy.io.loadmat('ExptDataSet_3Mar_Normalized.mat')
        
Data = scipy.io.loadmat('ExptDataForDLTrain_23May_normalized_Final.mat')
X = Data[sensor_fault_type]
Y = Data['Normal']

# Visualise the data
n_dof = X.shape[1]  #accessing the 2nd dimension
n = np.arange(X.shape[0]) #accessing the 1st dimension
for i in range(n_dof):
    damaged = X[n,i,0];   # just plotting the first data
    ax = plt.subplot(n_dof,1,i+1)
    plt.plot(n,damaged)
plt.show()

# Setting the training and testing data and preparing the model
X_reshaped = np.expand_dims(np.transpose(X, (2,0,1)), axis=3)
Y_reshaped = np.expand_dims(np.transpose(Y, (2,0,1)), axis=3)
totalN = X_reshaped.shape[0]
trainN = int(0.8*totalN)

train_X = X_reshaped[0:trainN,:,:,:]
train_Y = Y_reshaped[0:trainN,:,:,:]

test_X = X_reshaped[trainN:totalN,:,:,:]
test_Y = Y_reshaped[trainN:totalN,:,:,:]


# Define the model architecture
initializer = keras.initializers.glorot_normal(seed=None)   # xavier normal initialization

numEpochs = 100
activationFunc = 'tanh'
#activationFunc = 'relu'
#activationFunc = 'sigmoid'
learningRate = 0.001
batchSize = 25


# Dropout and L2 regularisation 
lambda_LR = 0
regularizer=keras.regularizers.l2(lambda_LR)
dropout_quotient = 0.7
dropout = keras.layers.Dropout(dropout_quotient, noise_shape=None, seed=None)

# Start the architecture
model = keras.Sequential()
# Convolutional layer 1
model.add(keras.layers.Conv2D(10, kernel_size=(31,5), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(200,8,1)))
# regularization  - remove this if it doesn't work
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.MaxPooling2D(pool_size=(2, 2), strides=None, padding='valid', data_format=None))
# Convolutional layer 2
model.add(keras.layers.Conv2D(20, kernel_size=(31,3), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(100,4,10)))
# regularization  - remove this if it doesn't work
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.MaxPooling2D(pool_size=(2,1), strides=None, padding='valid', data_format=None))

# Convolutional layer 3
#model.add(keras.layers.Conv2D(40, kernel_size=(31,3), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(50,5,30)))
# regularization  - remove this if it doesn't work
#model.add(keras.layers.BatchNormalization())
#model.add(keras.layers.MaxPooling2D(pool_size=(2,1), strides=None, padding='valid', data_format=None))

model.add(keras.layers.Flatten(data_format=None))
model.add(dropout)
model.add(Dense(100, kernel_initializer=initializer, activation=activationFunc))

#model.add(Dense(500, kernel_regularizer = regularizer, kernel_initializer=initializer, activation=activationFunc))
#model.add(Dense(500, kernel_initializer=initializer, activation=activationFunc))
model.add(Dense(4000, kernel_regularizer = regularizer, kernel_initializer=initializer, activation=activationFunc))
model.add(keras.layers.Reshape((50,4,20), input_shape=(4000,)))

# Deconvolutional layer1
model.add(keras.layers.Conv2DTranspose(20, kernel_size=(31,3), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(50,4,20)))
# regularization  - remove this if it doesn't work
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.UpSampling2D(size=(2, 1), data_format=None, interpolation='bilinear'))
#model.add(keras.layers.Conv2DTranspose(30, kernel_size=(31,3), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(50,5,40)))
# regularization  - remove this if it doesn't work
#model.add(keras.layers.BatchNormalization())
#model.add(keras.layers.UpSampling2D(size=(2, 1), data_format=None, interpolation='bilinear'))

model.add(keras.layers.Conv2DTranspose(10, kernel_size=(31,5), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(100,4,20)))
# regularization  - remove this if it doesn't work
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear'))

# Final layer (activation would be linear)
model.add(keras.layers.Conv2DTranspose(1, kernel_size=(31,5), activation='linear', kernel_initializer=initializer, padding='same', input_shape=(200,8,10)))

# Print the summary of the model for clarity
model.summary()

# Set up the optimisation process
adam = keras.optimizers.Adam(lr=learningRate, decay=1e-6, amsgrad=False)
model.compile(loss='mean_squared_error', optimizer=adam)  # for autoencoders/reconstruction this is the conventional loss function

# Model training and testing

testAccHisObj = TestAccuracyHistory()
history = model.fit(train_X, train_Y, epochs=numEpochs, batch_size=batchSize, verbose=1, validation_split=0.1, shuffle=True, callbacks=[testAccHisObj])
y_hat = model.predict(test_X, batch_size=None, verbose=1, steps=None)
y_hat_train = model.predict(train_X, batch_size=None, verbose=0, steps=None)
TestLoss =  tf.math.reduce_mean(keras.losses.mean_absolute_percentage_error(y_hat, test_Y))
with tf.Session() as sess:
    TestLoss = sess.run(TestLoss)
    
    
# Plot the figures    
n_dof=8
n = np.arange(200)
test_case = 1
plt.figure(figsize=(10,10))
for i in range(n_dof):

    damaged = test_Y[test_case,n,i,0];
    
    ax = plt.subplot(10,1,i+1)
    plt.plot(n,damaged,n,y_hat[test_case,n,i,0])
    
plt.show()

plt.figure(figsize=(10,10))
for i in range(n_dof):
    damaged = test_X[test_case,n,i,0];
    ax = plt.subplot(10,1,i+1)
    plt.plot(n,damaged,n,y_hat[test_case,n,i,0])
plt.show()
#
#
##email_body="""Code run successful with loss"""+str(TestLoss)
    
valid_case = 100
plt.figure(figsize=(10,10))
for i in range(n_dof):
    damaged_train = train_Y[valid_case,n,i,0];   
    ax = plt.subplot(10,1,i+1)
    plt.plot(n,damaged_train, n, y_hat_train[valid_case,n,i,0])  
plt.show()

plt.figure(figsize=(10,10))
for i in range(n_dof):
    damaged_train = train_X[valid_case,n,i,0];   
    ax = plt.subplot(10,1,i+1)
    plt.plot(n,damaged_train, n, y_hat_train[valid_case,n,i,0])  
plt.show()

stop_time = time.time()
print('The training takes %f second to finish'%(stop_time - start_time))

plt.figure
n=np.arange(numEpochs)
plt.plot(n,history.history['loss'],n,history.history['val_loss'])
plt.legend('Training loss', 'Validation loss')

mat={}
mat['y_hat_train']=y_hat_train
mat['y_hat']=y_hat
mat['train_Y']=train_Y
mat['train_X']=train_X
mat['test_X']=test_X
mat['test_Y']=test_Y
mat['Train_Loss'] = np.array(history.history['loss'])
mat['Validation_Loss'] = np.array(history.history['val_loss'])
mat['Test_Loss'] = np.array(testAccHisObj.test_loss)
mat['numEpochs'] = np.array(numEpochs)
mat['dropoutRate'] = dropout
mat['learningRate'] = learningRate
mat['lossFunction'] = 'mse'
mat['batchSize'] = batchSize

#scipy.io.savemat('Expt_OneFaultyRecon_Missing_normalized.mat', mat)
#scipy.io.savemat('Expt_OneFaultyRecon_Trend_normalized.mat', mat)
scipy.io.savemat('Expt_OneFaultyRecon_Random_normalized_Correct.mat', mat)






#scipy.io.savemat('Expt3thMarchDataResults_normalized.mat', mat)
#model.save('Expt3thMarchDataResults_normalized.h5')

#
#file_path = './Trained Models/' + 'Shuffled_data_Random' + '/'
#filemat =sensor_fault_type + '_' + date_time + '_LessParams.mat'
#scipy.io.savemat(file_path+filemat, mat)
#
#model_file_name = 'Shuffled_data_model.h5'
#model.save(file_path+model_file_name)