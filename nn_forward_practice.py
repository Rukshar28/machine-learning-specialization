import numpy as np

a_in = np.array([2.0, 1.0], dtype=float)

W = np.array([
    [1.0, 3.0],
    [2.0, -1.0]
], dtype=float)

b = np.array([1.0, 2.0])

m = len(a_in)
n = len(W[0])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))



def my_dense(a_in, W, b):
    unit_neuron = W.shape[1]
    
    activations = [  ]
    for j in range(unit_neuron):
        w = W[:,j]
        z_values = np.dot(w,a_in) +b[j]
        a = sigmoid(z_values)
        activations.append(a)
       
    return activations



def my_dense_v(A_in, W, b):
    z = np.matmul(A_in, W) + b
    a = sigmoid(z)
    return a

A_in = a_in.reshape(1, 2)
activations = my_dense_v(A_in, W, b)
print(activations)
print(activations.shape)
