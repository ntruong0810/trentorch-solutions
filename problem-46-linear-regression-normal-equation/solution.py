import numpy as np

def solve(X, y):
    """Fit ordinary least-squares linear regression with an intercept by solving the normal equations. The returned vector contains the intercept first, followed by feature coefficients."""

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    design = np.column_stack((np.ones(len(X)), X))
    return np.linalg.pinv(design.T @ design) @ design.T @ y
