import numpy as np

class LogisticRegressionGD:
    def __init__(self, lr=0.1, n_iters=10000, fit_intercept=True, tol=1e-6):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.theta_ = None
        self.loss_history_ = []

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        Xb = self._add_intercept(X)
        m, n = Xb.shape

        self.theta_ = np.zeros(n)
        prev_loss = np.inf

        for _ in range(self.n_iters):
            z = Xb @ self.theta_
            h = self._sigmoid(z)
            error = h - y
            grad = (Xb.T @ error) / m
            self.theta_ -= self.lr * grad

            # log-loss
            loss = -np.mean(y * np.log(h + 1e-15) + (1-y) * np.log(1-h + 1e-15))
            self.loss_history_.append(loss)

            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xb = self._add_intercept(X)
        return self._sigmoid(Xb @ self.theta_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)