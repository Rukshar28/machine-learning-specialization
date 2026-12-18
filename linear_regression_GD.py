# Machine Learning Practice: Linear Regression + Gradient Descent
# This file follows the formulas we practiced by hand.

# ------------------------------------------------------------
# 1. Training data and starting values
# ------------------------------------------------------------

x = [1, 2, 3]          # input features
y = [4, 5, 7]          # actual target values

w = 2                  # slope parameter
b = 1                  # intercept parameter
alpha = 0.01           # learning rate

m = len(x)             # number of training examples

print("LINEAR REGRESSION PRACTICE")
print("--------------------------")
print("x =", x)
print("y =", y)
print("w =", w)
print("b =", b)
print("alpha =", alpha)
print("m =", m)


# ------------------------------------------------------------
# 2. Prediction
#
# Formula:
# y_hat = w*x + b
# ------------------------------------------------------------

predictions = []

for i in range(m):
    y_hat = w * x[i] + b
    predictions.append(y_hat)

print("\n1. PREDICTIONS")

for i in range(m):
    print("x =", x[i], "| y =", y[i], "| y_hat =", predictions[i])


# ------------------------------------------------------------
# 3. Error
#
# Formula:
# error = y_hat - y
# ------------------------------------------------------------

errors = []

for i in range(m):
    error = predictions[i] - y[i]
    errors.append(error)

print("\n2. ERRORS")

for i in range(m):
    print("y_hat =", predictions[i], "| y =", y[i], "| error =", errors[i])


# ------------------------------------------------------------
# 4. Squared error
#
# Formula:
# squared_error = (y_hat - y)^2
#
# The square is used in the cost calculation.
# ------------------------------------------------------------

squared_errors = []

for i in range(m):
    squared_error = errors[i] ** 2
    squared_errors.append(squared_error)

print("\n3. SQUARED ERRORS")

for i in range(m):
    print("error =", errors[i], "| squared error =", squared_errors[i])


# ------------------------------------------------------------
# 5. Cost J
#
# Formula:
# J = (1 / (2*m)) * sum((y_hat - y)^2)
# ------------------------------------------------------------

cost = sum(squared_errors) / (2 * m)

print("\n4. COST J")
print("J =", cost)


# ------------------------------------------------------------
# 6. Gradient for b
#
# Formula:
# dJ/db = (1/m) * sum(y_hat - y)
#
# Notice: no squared error here.
# ------------------------------------------------------------

gradient_b = 0

for i in range(m):
    gradient_b += errors[i]

gradient_b = gradient_b / m

print("\n5. GRADIENT FOR b")
print("dJ/db =", gradient_b)


# ------------------------------------------------------------
# 7. Gradient for w
#
# Formula:
# dJ/dw = (1/m) * sum((y_hat - y) * x)
# ------------------------------------------------------------

gradient_w = 0

for i in range(m):
    gradient_w += errors[i] * x[i]

gradient_w = gradient_w / m

print("\n6. GRADIENT FOR w")
print("dJ/dw =", gradient_w)


# ------------------------------------------------------------
# 8. One Gradient Descent update
#
# Formula:
# w_new = w - alpha * dJ/dw
# b_new = b - alpha * dJ/db
# ------------------------------------------------------------

w_new = w - alpha * gradient_w
b_new = b - alpha * gradient_b

print("\n7. ONE GD UPDATE")
print("old w =", w)
print("old b =", b)
print("new w =", w_new)
print("new b =", b_new)


# ------------------------------------------------------------
# 9. Repeated Gradient Descent
#
# Each iteration:
# prediction -> error -> cost -> gradients -> update w,b
# ------------------------------------------------------------

iterations = 10

# Start again from the original values.
w = 2
b = 1

print("\nREPEATED GRADIENT DESCENT")
print("--------------------------")

for iteration in range(iterations):

    # Predictions and errors
    predictions = []
    errors = []

    for i in range(m):
        y_hat = w * x[i] + b
        predictions.append(y_hat)

        error = y_hat - y[i]
        errors.append(error)

    # Cost J
    squared_errors = []

    for i in range(m):
        squared_error = errors[i] ** 2
        squared_errors.append(squared_error)

    cost = sum(squared_errors) / (2 * m)

    # Gradient for w
    gradient_w = 0

    for i in range(m):
        gradient_w += errors[i] * x[i]

    gradient_w = gradient_w / m

    # Gradient for b
    gradient_b = 0

    for i in range(m):
        gradient_b += errors[i]

    gradient_b = gradient_b / m

    # GD update
    w = w - alpha * gradient_w
    b = b - alpha * gradient_b

    print(
        "Iteration:", iteration + 1,
        "| Cost:", round(cost, 4),
        "| w:", round(w, 4),
        "| b:", round(b, 4)
    )

print("\nFINAL VALUES")
print("w =", w)
print("b =", b)


# ------------------------------------------------------------
# YOUR PRACTICE
# ------------------------------------------------------------
# Try changing:
#
# 1. x and y
# 2. starting w and b
# 3. alpha = 0.1
# 4. alpha = 0.001
# 5. iterations = 50
#
# Then observe:
#
# A. Does cost change each iteration?
# B. Does cost generally decrease?
# C. How do w and b change?
# D. What happens when alpha is smaller?
# E. What happens when alpha is larger?
#
# ------------------------------------------------------------
