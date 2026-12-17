
"""
Machine Learning Specialization
Course 2: Advanced Learning Algorithms
Week 2: Neural Network Training and Multiclass Classification

Objective:
Build, train, and use a neural network to classify examples
into one of three mutually exclusive classes.

Architecture:
2 input features -> 8 ReLU neurons -> 4 ReLU neurons
-> 3 linear output neurons

Concepts:
- TensorFlow / Keras
- Sequential and Dense layers
- ReLU and linear activations
- Adam optimizer
- Sparse categorical cross-entropy
- Logits and softmax
- argmax for predicted class selection
"""

# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import numpy as np
import tensorflow as tf

# NumPy: Used to create and manipulate numerical arrays.
# TensorFlow: Used to build, train, and run the neural network.


# ============================================================
# 2. PREPARE TRAINING DATA
# ============================================================

# X contains 9 training examples.
# Each example has 2 features: [size, weight].
#
# X.shape = (9, 2)
# 9 rows = 9 examples
# 2 columns = 2 input features

X = np.array([
    [1.0, 1.2],
    [1.2, 0.9],
    [0.8, 1.1],
    [4.0, 4.2],
    [4.2, 3.8],
    [3.9, 4.1],
    [7.0, 7.2],
    [7.2, 6.8],
    [6.9, 7.1]
], dtype=np.float32)

# float32 is commonly used for TensorFlow numerical inputs.

# y contains the actual class labels for the 9 examples.
#
# Class 0: First three examples
# Class 1: Next three examples
# Class 2: Last three examples
#
# These are integer class labels, NOT one-hot encoded labels.
# That is why we use SparseCategoricalCrossentropy.

y = np.array([
    0, 0, 0,
    1, 1, 1,
    2, 2, 2
], dtype=np.int32)


# ============================================================
# 3. CREATE THE NEURAL NETWORK
# ============================================================

# Sequential:
# Connects layers in order.
# The output of one layer becomes the input of the next layer.
#
# Dense:
# A fully connected layer.
# Each neuron receives all activations from the previous layer.
#
# Within each neuron:
# z = w . x + b
# a = g(z)
#
# Keras automatically creates the weights and biases.

model = tf.keras.Sequential([

    # Each training example has 2 input features.
    # The comma in (2,) indicates a one-element Python tuple.
    tf.keras.Input(shape=(2,)),

    # First hidden layer:
    # 8 neurons using ReLU.
    # ReLU(z) = max(0, z)
    # Negative z -> 0
    # Positive z -> z
    tf.keras.layers.Dense(
        units=8,
        activation='relu'
    ),

    # Second hidden layer:
    # 4 neurons, each receiving 8 activations.
    tf.keras.layers.Dense(
        units=4,
        activation='relu'
    ),

    # Output layer:
    # 3 neurons because there are 3 possible classes.
    #
    # Linear activation means a = z.
    # The output values are raw logits, NOT probabilities.
    #
    # Softmax is handled by the loss calculation during training
    # because we use from_logits=True.
    tf.keras.layers.Dense(
        units=3,
        activation='linear'
    )

])


# ============================================================
# 4. COMPILE THE MODEL
# ============================================================

# compile() configures HOW the neural network will be trained.
# It does not perform training or update weights.
#
# Adam:
# Optimizer that adjusts weights and biases using gradients,
# with adaptive per-parameter update sizes.
#
# learning_rate=0.001:
# Sets the base learning rate for Adam.
#
# SparseCategoricalCrossentropy:
# Loss function for mutually exclusive multiclass classification
# where actual labels are integers such as 0, 1, and 2.
#
# from_logits=True:
# Tells the loss function that the model outputs RAW LOGITS.
# TensorFlow computes the softmax-related loss internally
# in a numerically stable way.
#
# accuracy:
# Measures how many training examples are classified correctly.

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=['accuracy']
)


# ============================================================
# 5. TRAIN THE NEURAL NETWORK
# ============================================================

# fit(X, y):
# Trains the model using input features X and actual labels y.
#
# During training:
# 1. Forward propagation produces logits.
# 2. The loss function compares predictions with actual labels.
# 3. Backpropagation calculates gradients.
# 4. Adam uses gradients to update weights and biases.
# 5. This process repeats across training epochs.
#
# epochs=200:
# The model makes 200 complete passes through the training data.
#
# history:
# Stores training metrics such as loss and accuracy by epoch.

history = model.fit(
    X,
    y,
    epochs=200,
    verbose=0
)

# [-1] accesses the last recorded epoch's value.

final_loss = history.history['loss'][-1]
final_accuracy = history.history['accuracy'][-1]

print("Final training loss:", final_loss)
print("Final training accuracy:", final_accuracy * 100, "%")


# ============================================================
# 6. PREPARE NEW DATA FOR PREDICTION
# ============================================================

# These are 3 new examples.
# Each example must have the same 2 input features.
#
# X_new.shape = (3, 2)

X_new = np.array([
    [1.1, 1.0],
    [4.1, 4.0],
    [7.1, 7.0]
], dtype=np.float32)


# ============================================================
# 7. PREDICT RAW LOGITS
# ============================================================

# predict():
# Runs forward propagation using the trained weights and biases.
# It does NOT update the model parameters.
#
# Because the final activation is 'linear',
# the results are raw logits, not probabilities.
#
# logits.shape = (3, 3)
# 3 rows = 3 new examples
# 3 columns = scores for Class 0, Class 1, Class 2

logits = model.predict(X_new, verbose=0)

print("\nRaw logits:")
print(logits)


# ============================================================
# 8. CONVERT LOGITS INTO PROBABILITIES USING SOFTMAX
# ============================================================

# tf.nn.softmax():
# Converts raw logits into multiclass probabilities.
#
# Softmax formula:
#
# probability_j = exp(z_j) / sum(exp(z_k))
#
# It considers ALL class logits when calculating each probability.
#
# Properties:
# 1. Each probability is between 0 and 1.
# 2. Probabilities in each row sum to approximately 1.
# 3. The highest logit produces the highest probability.
#
# axis=1:
# Apply softmax ACROSS THE THREE CLASS COLUMNS of each example,
# not across different examples.
#
# probabilities.shape = (3, 3)

probabilities = tf.nn.softmax(logits, axis=1)

print("\nSoftmax probabilities:")
print(probabilities.numpy())

# Example:
# [0.70, 0.20, 0.10]
#
# Class 0 = 70%
# Class 1 = 20%
# Class 2 = 10%
#
# These values are illustrative, not fixed model outputs.


# ============================================================
# 9. SELECT PREDICTED CLASS USING ARGMAX
# ============================================================

# tf.argmax():
# Returns the INDEX of the largest value.
#
# Example:
# probabilities = [0.20, 0.65, 0.15]
# argmax returns 1 because index 1 has the largest probability.
#
# Python uses zero-based indexing:
# Index 0 -> Class 0
# Index 1 -> Class 1
# Index 2 -> Class 2
#
# axis=1:
# Find the highest-probability CLASS in each row.
#
# yhat contains one predicted class per example.
#
# Note:
# tf.argmax(logits, axis=1) would produce the same class indices,
# because softmax preserves the ordering of the logits.

yhat = tf.argmax(probabilities, axis=1)

print("\nPredicted class indices:")
print(yhat.numpy())


# ============================================================
# 10. DISPLAY READABLE PREDICTION RESULTS
# ============================================================

# Display each new example alongside its class probabilities
# and predicted class.
#
# .numpy() converts TensorFlow tensors to NumPy arrays.

print("\nPrediction details:")

for i in range(len(X_new)):
    print(f"\nExample {i + 1}: {X_new[i]}")
    print(f"Class probabilities: {probabilities[i].numpy()}")
    print(f"Predicted class: {yhat[i].numpy()}")


# ============================================================
# IMPORTANT REVISION NOTES
# ============================================================

# Sequential -> Defines the neural network layer sequence.
#
# Dense -> Fully connected layer; Keras manages W and b.
#
# ReLU -> max(0, z); commonly used in hidden layers.
#
# Linear -> Returns z directly; produces raw logits here.
#
# compile() -> Configures optimizer, loss, and metrics.
#
# fit() -> Trains the network and updates weights and biases.
#
# predict() -> Performs inference; no parameter updates.
#
# Adam -> Adaptive gradient-based optimizer.
#
# SparseCategoricalCrossentropy -> Loss for integer labels
# in mutually exclusive multiclass classification.
#
# from_logits=True -> The loss function expects raw logits.
#
# tf.nn.softmax() -> Converts logits to probabilities that sum to 1.
#
# tf.argmax() -> Returns the index of the largest value.
#
# accuracy -> Fraction of examples classified correctly.
#
# loss -> Cross-entropy measure; NOT an error percentage.
#
# Re-running this script creates and trains a NEW model.
# Random initial weights may produce different results.
