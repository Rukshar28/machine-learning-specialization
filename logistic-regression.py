import numpy as np

X = np.array([
    [2.0, 1.0],
    [1.0, 3.0],
    [4.0, 2.0]
], dtype=float)

w = np.array([0.6, -0.4], dtype=float)
b = 0.2
y = np.array([1, 0, 1], dtype=float)

alpha = 0.1
lambda_ = 1000

m= len(X)
n=len(X[0])

def sigmoid(z):
    f = 1 / (1 + np.exp(-z))
    return f

iterations = 2
for iteration in range(iterations):
    # print("iteration =", iteration + 1)
    z=[]
    for i in range(m):
        z_hat = np.dot(X[i], w) + b
        z.append(z_hat)

    f_values = []
    for i in range(m):
        f = sigmoid(z[i])
        f_values.append(f)

    f_values = np.array(f_values)

    predictions = []
    for i in range(m):
        if f_values[i] >= 0.5:
            prediction = 1
        else:
            prediction = 0
        predictions.append(prediction)

    print("predictions =", predictions)

    # losses = []
    # for i in range(m):
    #     if y[i] == 1:
    #         l = -np.log(f_values[i])
    #     else:
    #         l = -np.log(1 - f_values[i])
    #     losses.append(l)


    # cost = sum(losses) / m
    comb_losses = []
    for i in range(m):
        comb_loss = ((y[i] * np.log(f_values[i])) + ((1 - y[i]) * np.log(1 - f_values[i])))
        comb_losses.append(comb_loss)
    comb_losses_sum = -sum(comb_losses)/m


    # print("cost =", cost)

    w_squares =[]
    for j in range(n):
        w_square = w[j] ** 2
        w_squares.append(w_square)

    reg_term = sum(w_squares) * (lambda_ / (2 * m))


    cost_reg = comb_losses_sum + reg_term
    # print("cost_reg =", cost_reg)

    gradient_w = np.zeros(n)

    for i in range(m):
        gradient_w += (f_values[i] - y[i]) * X[i]
    

    gradient_w = gradient_w / m 
    # print("gradient_w =", gradient_w)

    # gradient_b = sum(f_values - y) / m
    gradient_b = np.sum(f_values - y) / m
    # print("gradient_b =", gradient_b)

    reg_term_w = np.zeros(n)

    for j in range(n): 
        reg_term_w[j] = w[j] * (lambda_ / m)

    gradient_w_reg = gradient_w + reg_term_w 
    # print("gradient_w_reg =", gradient_w_reg)


    w_new = w - (alpha * gradient_w_reg)
    b_new = b - (alpha * gradient_b)
    if iteration +1 == 1 or iteration +1 == 100 or iteration +1 == 200 or iteration +1 == 300 or iteration +1 == 400 or iteration +1 == 500 or iteration +1 == 600 or iteration +1 == 700 or iteration +1 == 800 or iteration +1 == 900 or iteration +1 == 1000 :
        print("\n iteration =", iteration + 1)
        print("cost =", cost_reg)
        print("w =", w)
        print("b =", b)
        print("w_new =", w_new)
        print("b_new =", b_new)

    w = w_new
    b = b_new



