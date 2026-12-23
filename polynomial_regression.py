import numpy as np

x = np.array([2, 3, 4], dtype=float)

w = np.array([1.0, 0.5, 0.1])
y = np.array([7.0, 13.0, 20.0])
b = 2
alpha = 0.01

m = len(x)
x_squares =[]
x_cubes = []
for i in range(m):
    x_square = x[i] ** 2
    x_cube = x[i] ** 3
    x_squares.append(x_square)
    x_cubes.append(x_cube)

x_new = np.column_stack((x, x_squares, x_cubes))

m_new = len(x_new)
n_new = len(x_new[0])
#iteration
iterations = 10
for iteration in range(iterations):
    # print("iteration =", iteration + 1)
    #prediction
    predictions = []

    for i in range(m_new):
        y_hat = np.dot(x_new[i], w) + b
        predictions.append(y_hat)

    #error
    errors = []

    for i in range(m_new):
        error = predictions[i] - y[i]
        errors.append(error)

    #squared error
    squared_errors = []

    for i in range(m_new):
        squared_error = errors[i] ** 2
        squared_errors.append(squared_error)

    cost = sum(squared_errors) / (2 * m_new)

    #gradient
    gradient_w = np.zeros(n_new)

    for i in range(m_new):
        gradient_w += errors[i] * x_new[i]

    gradient_w = gradient_w / m_new

    #gradient b
    gradient_b = 0

    gradient_b = sum(errors) / m_new


    #gradiat
    w_new = w - alpha * gradient_w
    b_new = b - alpha * gradient_b

    # print(
    # "iteration", iteration + 1,
    # "w =", np.round(w, 6),
    # "b =", round(b, 6),
    # "cost =", round(cost, 6)
    # )   

    #gradient update
    # w = w_new
    # b = b_new
# print("w =", w)
# print("b =", b)
x_scaled = x_new.copy()


for j in range(n_new):
    x_scaled_mean = np.mean(x_scaled[:, j])
    standard_deviation = np.std(x_scaled[:, j])
    for i in range(m_new):
        x_scaled[i, j] = (x_scaled[i, j] - x_scaled_mean) /standard_deviation
print("x_new =", x_new)
print("x_scaled =", x_scaled)

for iteration in range(iterations):

    predictions = []

    for i in range(m_new):
        y_hat = np.dot(x_scaled[i], w) + b
        predictions.append(y_hat)
    print("predictions =", predictions)
    errors = []

    for i in range(m_new):
        error = predictions[i] - y[i]
        errors.append(error)

    squared_errors = []

    for i in range(m_new):
        squared_error = errors[i] ** 2
        squared_errors.append(squared_error)

    cost = sum(squared_errors) / (2 * m_new)

    #gradient
    gradient_w = np.zeros(n_new)

    for i in range(m_new):
        gradient_w += errors[i] * x_scaled[i]

    gradient_w = gradient_w / m_new

    #gradient b
    gradient_b = 0

    gradient_b = sum(errors) / m_new

    #gradiat
    w_new = w - alpha * gradient_w
    b_new = b - alpha * gradient_b

    print(
        "iteration", iteration + 1,
        "w =", np.round(w, 6),
        "b =", round(b, 6),
        "cost =", round(cost, 6)
    )

    #gradient update
    w = w_new
    b = b_new





