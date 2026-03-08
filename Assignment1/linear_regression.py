import numpy as np

class LinearRegression:
    def __init__(self, lr=0.001, n_iters=20000, fit_intercept=True, tol=1e-12):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.theta_ = None

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        ones = np.ones((X.shape[0], 1))
        return np.hstack([ones, X])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:                      
            X = X.reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1)
    
        Xb = self._add_intercept(X)
        m, n = Xb.shape
    
        self.theta_ = np.zeros(n)
        prev_loss = np.inf
    
        for _ in range(self.n_iters):
            y_pred = Xb @ self.theta_
            error = y_pred - y
    
            loss = (error @ error) / (2 * m)     # MSE/2
            grad = (Xb.T @ error) / m
            self.theta_ -= self.lr * grad
    
            if self.tol is not None and abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        return self

    def predict(self, X):
        if self.theta_ is None:
            raise ValueError("Model is not fitted yet.")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:                      
            X = X.reshape(-1, 1)
        Xb = self._add_intercept(X)
        return Xb @ self.theta_