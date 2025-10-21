import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array 
import tensorflow as tf
import tensorflow.keras.layers as tfl
import tensorflow.keras.regularizers as regularizers
#1. Pre-processing
#a. Load the Dataset
path = "E:\\Deep-Learning-Specialization\\Convolutional-Neural-Networks\\Functional-Models-in-Tensorflow\\DATASET"

#b. determine image dimensions
img_height, img_width = 64, 64

#c. prepare the lists
X = []
Y = []
class_names = sorted(os.listdir(path))
for label, class_name in enumerate(class_names):
    class_folder = os.path.join(path, class_name)
    for img_file in os.listdir(class_folder):
        img_path = os.path.join(class_folder, img_file)
        img = load_img(img_path, target_size = (img_height, img_width))
        img_array = img_to_array(img)
        X.append(img_array)
        Y.append(label)

#dConvert to arrays and normalize the images
X = np.array(X, dtype = "float32") / 255.
Y = np.array(Y)

#e. split the data into train/test sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42, stratify = Y)

#f. convert to one-hot encoding
num_classes = len(class_names)
Y_train = to_categorical(Y_train, num_classes)
Y_test = to_categorical(Y_test, num_classes)

#2. Define the Functional Model
def functional_model(input_shape, lambd = 0.001):
    input_img = tf.keras.Input(shape = input_shape)
    l2_reg = regularizers.l2(lambd)
    #Conv2D layer
    Z1 = tfl.Conv2D(filters = 8, kernel_size = (4, 4), strides = 1, padding = "same", kernel_regularizer=l2_reg)(input_img)
    #Batch Normalization
    B1 = tfl.BatchNormalization()(Z1)
    #ReLU layer
    A1 = tfl.ReLU()(B1)
    #MaxPool layer
    P1 = tfl.MaxPool2D(pool_size = (8, 8), strides = 8, padding = "same")(A1)
    #Conv2D layer
    Z2 = tfl.Conv2D(filters = 16, kernel_size = (2, 2), strides = 1, padding = "same")(P1)
    #ReLU layer
    A2 = tfl.ReLU()(Z2)
    #MaxPool layer
    P2 = tfl.MaxPool2D(pool_size = (4, 4), strides = 4, padding = "same")(A2)
    #Flatten
    F = tfl.Flatten()(P2)
    #Dropout
    D1 = tfl.Dropout(rate=0.3)(F)
    #Dense
    outputs = tfl.Dense(units = num_classes, activation = "softmax")(D1)
    model = tf.keras.Model(inputs = input_img, outputs = outputs)
    return model

#Train the model
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, Y_train)).batch(64)
test_dataset = tf.data.Dataset.from_tensor_slices((X_test, Y_test)).batch(64)

conv_model = functional_model((64, 64, 3), lambd = 0.001)
conv_model.compile(optimizer = "adam", loss = "categorical_crossentropy", metrics = ["accuracy"])
history = conv_model.fit(train_dataset, validation_data = test_dataset, epochs = 350)