# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
# "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
# Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
# If you use this code, please cite the paper above. (MIT License)
# -------------------------------------------------------------------------
"""
Created on Sat Nov 30 15:56:01 2019

@author: New User
"""
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 30 14:49:10 2019

@author: srh11
"""

import numpy as np
import keras 
import scipy.io
from keras.layers import Activation, Dense
from keras import backend as K
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix


from datetime import date
now = date.today()
date_time = now.strftime("%m_%d")
# plot formatting
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['figure.figsize'] = [5, 3]
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 1200
plt.rcParams["font.family"] = "Times New Roman"
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

import time
start_time = time.time() # start timing

#Data = scipy.io.loadmat('DataSet_A.mat')
#Data = scipy.io.loadmat('DataSet_C.mat')
Data = scipy.io.loadmat('ExptDataForDLTrain_23May_normalized_Final.mat')

# Store the test accuracy after every epoch
class TestAccuracyHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.test_loss = []

    def on_epoch_end(self, batch, logs={}):
#        Why is test loss getting twice
        test_loss = self.model.evaluate(test_X, test_Y, verbose=0)[0]
#        print(test_loss)
#        loss = self.model.history['loss']
#        val_loss = self.model.history['val_loss']
        #print(test_loss)
        self.test_loss.append(test_loss)
#        print(self.test_loss)
        n=np.size(self.test_loss)
        plt.figure()
#        plt.plot(np.arange(n),test_loss,np.arange(n),loss,np.arange(n),val_loss)
        plt.plot(np.arange(n), np.transpose(np.asarray(self.test_loss)))
#        plt.pause(0.05)
        plt.show()

''' 
Data Organisation - 
Data is organised in the following way - 
Normal - 00001
Missing - 00010
Random - 00100
Jump - 01000
Trend - 10000
'''
repeats = Data['Normal'].shape[2]
a1 = np.array([[0,0,0,0,1]])
a2 = np.array([[0,0,0,1,0]])
a3 = np.array([[0,0,1,0,0]])
a4 = np.array([[0,1,0,0,0]])
a5 = np.array([[1,0,0,0,0]])

X = np.dstack((Data['Normal'], Data['Missing'], Data['Random'], Data['Jump'], Data['Trend']))
Y = np.vstack((np.repeat(a1, repeats, axis=0), np.repeat(a2, repeats, axis=0), np.repeat(a3, repeats, axis=0), np.repeat(a4, repeats, axis=0), np.repeat(a5, repeats, axis=0)))


# Visualise the data
n_dof = X.shape[1]  #accessing the 2nd dimension
n = np.arange(X.shape[0]) #accessing the 1st dimension
datatype = 3 # refer to the comments earlier to know the sequence
k = 100 # Test case for the mistake type - between zero to 10000
for i in range(n_dof):
    damaged = X[n,i,10000*(datatype)+k];   # just plotting the first data
    ax = plt.subplot(n_dof,1,i+1)
    plt.plot(n,damaged)
plt.show()

# Remark - The jump is not very obvious even for a human. The 
# issue with this type of data organisation is that the jumps 
# are occuring but given the way they are generated it is not 
# obvious in few frames whereas very obvious in other


# Setting the training and testing parameters and preparing the model
X_reshaped = np.expand_dims(np.transpose(X, (2,0,1)), axis=3)
Y_reshaped = Y
totalN = X_reshaped.shape[0]
trainN = int(0.8*totalN)

# Shuffle the data
X_reshaped, Y_reshaped = shuffle(X_reshaped, Y_reshaped, random_state=0)

#validationN = int(0.1*totalN)
train_X = X_reshaped[0:trainN,:,:,:]
train_Y = Y_reshaped[0:trainN,:,]
#validation_X = X_reshaped[trainN:trainN+validationN,:,:,:]
#validation_Y = Y_reshaped[trainN:trainN+validationN,:,:,:]
test_X = X_reshaped[trainN:totalN,:,:,:]
test_Y = Y_reshaped[trainN:totalN,:,]


# Define the model architecture
initializer = keras.initializers.glorot_normal(seed=None)   # xavier normal initialization

activationFunc = 'tanh'
#activationFunc = 'relu'
#activationFunc = 'sigmoid'

dropout_quotient = 0.5
dropout = keras.layers.Dropout(dropout_quotient, noise_shape=None, seed=None)
model = keras.Sequential()

# Convolutional layer 1
model.add(keras.layers.Conv2D(10, kernel_size=(11,1), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(200,8,1)))
model.add(keras.layers.MaxPooling2D(pool_size=(2, 1), strides=None, padding='valid', data_format=None))
# Convolutional layer 2
model.add(keras.layers.Conv2D(20, kernel_size=(5,1), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(100,8,10)))
model.add(keras.layers.MaxPooling2D(pool_size=(2,1), strides=None, padding='valid', data_format=None))

## Convolutional layer 3
#model.add(keras.layers.Conv2D(40, kernel_size=(31,1), activation=activationFunc, kernel_initializer=initializer, padding='same', input_shape=(50,5,30)))
#model.add(keras.layers.MaxPooling2D(pool_size=(2,1), strides=None, padding='valid', data_format=None))

# Flatten the results for input to fully connected layers
model.add(keras.layers.Flatten(data_format=None))
model.add(dropout)

# Fully connected layers - 1000 -> 100 -> 5  -> softmax
#model.add(Dense(1000, kernel_initializer=initializer, activation=activationFunc))
model.add(Dense(100, kernel_initializer=initializer, activation=activationFunc))
model.add(Dense(5, kernel_initializer=initializer, activation='linear'))
model.add(keras.layers.Softmax(axis=-1))

# Print the summary of the model for clarity
model.summary()

# Set up the optimisation process
adam = keras.optimizers.Adam(lr=0.0002, beta_1=0.9, beta_2=0.999, amsgrad=False)
model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])  # for autoencoders/reconstruction this is the conventional loss function

# Model training and testing
#model.fit(train_X, train_Y, epochs=1000, batch_size=50)
testAccHisObj = TestAccuracyHistory()
history = model.fit(train_X, train_Y, epochs=200, batch_size=1000, verbose=1, validation_split=0.1, shuffle=True, callbacks=[testAccHisObj])
y_hat = model.predict(test_X, batch_size=None, verbose=1, steps=None)
y_hat_train = model.predict(train_X, batch_size=None, verbose=0, steps=None)
TestLoss =  tf.math.reduce_mean(keras.losses.binary_crossentropy(y_hat, test_Y))
TestAccuracy =  tf.math.reduce_mean(keras.metrics.categorical_accuracy(y_hat, test_Y))

TrainLoss =  tf.math.reduce_mean(keras.losses.binary_crossentropy(y_hat_train, train_Y))
TrainAccuracy =  tf.math.reduce_mean(keras.metrics.categorical_accuracy(y_hat_train, train_Y))

with tf.Session() as sess:
    TrainLoss = sess.run(TrainLoss)
    TrainAccuracy = sess.run(TrainAccuracy)
    TestLoss = sess.run(TestLoss)
    TestAccuracy = sess.run(TestAccuracy)
    
stop_time = time.time()
print('The training takes %f second to finish'%(stop_time - start_time))

# Form the confusion matrix
print('Confusion Matrix')
y_hat = np.argmax(y_hat, axis=1)
test_Y = np.argmax(test_Y, axis=1)
confusion_matrix = confusion_matrix(test_Y, y_hat)
print(confusion_matrix)
print('Classification Report')
target_names = ['Normal', 'Missing', 'Random', 'Jump', 'Trend']
print(classification_report(test_Y, y_hat, target_names=target_names))

mat={}
mat['confusion_matrix'] = confusion_matrix
mat['test_loss']= np.array(testAccHisObj.test_loss)
mat['train_loss'] = np.array(history.history['loss'])
mat['val_loss'] = np.array(history.history['val_loss'])
mat['train_Y']=train_Y
mat['train_X']=train_X
mat['y_hat_train'] = y_hat_train
mat['test_X']=test_X
mat['test_Y']=test_Y
mat['y_hat_test'] = y_hat

#file_path = './'
#filemat ='classification' + '_' + date_time + '.mat'
#scipy.io.savemat(file_path+filemat, mat)


#scipy.io.savemat('OneFaulty_Classifier.mat', mat)
scipy.io.savemat('Expt_OneFaulty_Classifier_DataC_e200.mat', mat)