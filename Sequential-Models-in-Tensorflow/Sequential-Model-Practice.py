import numpy as np
import h5py
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow.keras.layers as tfl
import tensorflow as tf

#We use the happy house dataset, provided by Andrew Ng's Deep Learning Specialization on Coursera
X_train_orig = h5py.File("E:\\Deep-Learning-Specialization\\Convolutional Neural Networks\\Sequential-Models-in-Tensorflow\\train_happy.h5", "r")["train_set_x"][:]
Y_train_orig = h5py.File("E:\\Deep-Learning-Specialization\\Convolutional Neural Networks\\Sequential-Models-in-Tensorflow\\train_happy.h5", "r")["train_set_y"][:]
X_test_orig = h5py.File("E:\\Deep-Learning-Specialization\\Convolutional Neural Networks\\Sequential-Models-in-Tensorflow\\test_happy.h5", "r")["test_set_x"][:]
Y_test_orig = h5py.File("E:\\Deep-Learning-Specialization\\Convolutional Neural Networks\\Sequential-Models-in-Tensorflow\\test_happy.h5", "r")["test_set_y"][:]

#Normalize the images 
X_train = X_train_orig / 255.
X_test = X_test_orig / 255.

#reshape the outputs to 1-D arrays
Y_train = Y_train_orig.reshape((-1, 1))
Y_test = Y_test_orig.reshape((-1, 1)) # keras expects the shape as (no. of samples, 1)

#Define a function for the Sequential Model
def happyModel():
    model = tf.keras.Sequential([
        tfl.ZeroPadding2D(padding = (3, 3), input_shape = (64, 64, 3)),
        tfl.Conv2D(filters = 32, kernel_size = (7, 7), strides = 1),
        tfl.BatchNormalization(axis = 3),
        tfl.ReLU(),
        tfl.MaxPool2D(), # default 2x2 pooling
        tfl.Flatten(),
        tfl.Dense(units = 1, activation = "sigmoid")
    ])
    return model

happy_model = happyModel()
print(happy_model.summary()) # get the trainable and non-trainable parameters.
#Here, we will have 64non-trainable parameters(gamma and beta of the natch norm layer)

#compile the model with appropriate optimizers and loss functions
happy_model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"]) 

print(X_train.shape, Y_train.shape) #check if the cardinality is good or not
happy_model.fit(X_train, Y_train, epochs = 10, batch_size = 16) # train the model
happy_model.evaluate(X_test, Y_test) #evaluate the model on test set
