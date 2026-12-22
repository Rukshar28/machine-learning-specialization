import numpy as np

X = np.array([
    [1000, 2],
    [1500, 3],
    [2000, 4]
], dtype=float)

m = len(X)
n = len(X[0])

for j in range(n):
    print("Feature", j)

    max_x = np.max(X[:, j])
    min_x = np.min(X[:, j])
    mean_x = np.mean(X[:, j])
    range_x = max_x - min_x
    deviation = np.std(X[:, j])

    for i in range(m):
        X[i, j] = (X[i, j] - mean_x) / deviation
        print(X[i, j])
