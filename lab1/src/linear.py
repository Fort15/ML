import numpy as np


class ZScore:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MinMax:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.range_ = X.max(axis=0) - self.min_
        self.range_[self.range_ == 0] = 1
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.min_) / self.range_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MyLinearRegression:
    def __init__(self, method='analytic', alpha=0, lr=None,
                 n_iter=6000, epochs=70, seed=42,
                 l1=0, l2=0, lp=0, p=2):
        self.method, self.alpha = method, alpha
        self.lr, self.n_iter, self.epochs = lr, n_iter, epochs
        self.seed = seed
        self.l1, self.l2, self.lp, self.p = l1, l2, lp, p

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),):
            raise ValueError('Проверить форму X и y')
        if min(self.alpha, self.l1, self.l2, self.lp) < 0 or self.p < 1:
            raise ValueError('Штрафы >= 0, степень p >= 1')

        n, d = X.shape
        A = np.column_stack((np.ones(n), X))
        self.history_ = []
        l1_total = self.l1 + (self.lp if self.p == 1 else 0)
        l2_total = self.l2 + (2 * self.lp if self.p == 2 else 0)

        if self.method == 'analytic':
            if l1_total or (self.lp and self.p != 2):
                raise ValueError('Для L1 и Lp (p != 2) используйте method="gd"')

            ridge = self.alpha + n * l2_total
            if ridge > 0:
                penalty = np.diag(np.r_[0., np.ones(d)])
                w = np.linalg.solve(A.T @ A + ridge * penalty, A.T @ y)
            else:
                w = np.linalg.lstsq(A, y, rcond=None)[0]

        elif self.method == 'gd':
            rate = self.lr if self.lr is not None else 0.05
            w = np.r_[y.mean(), np.zeros(d)]
            for i in range(self.n_iter):
                error = A @ w - y
                grad = A.T @ error / n
                grad[1:] += (self.alpha/n + l2_total) * w[1:]
                if self.lp and self.p not in (1, 2):
                    grad[1:] += self.lp*self.p * np.sign(w[1:]) * np.abs(w[1:])**(self.p-1)
                next_w = w - rate * grad
                if l1_total:
                    v = next_w[1:]
                    next_w[1:] = np.sign(v) * np.maximum(np.abs(v) - rate*l1_total, 0)
                if i % 100 == 0:
                    self.history_.append((i, float(np.mean(error**2))))
                if np.max(np.abs(next_w - w)) < 1e-9:
                    w = next_w
                    break
                w = next_w

        elif self.method == 'sgd':
            rng = np.random.default_rng(self.seed)
            rate = self.lr if self.lr is not None else min(
                0.01, 0.25 / np.max(np.sum(A*A, axis=1)))
            w = np.r_[y.mean(), np.zeros(d)]
            avg = np.zeros_like(w)
            count = 0
            for epoch in range(self.epochs):
                for i in rng.permutation(n):
                    error = A[i] @ w - y[i]
                    grad = error * A[i]
                    grad[1:] += (self.alpha/n + l2_total) * w[1:]
                    if self.lp and self.p not in (1, 2):
                        grad[1:] += self.lp*self.p * np.sign(w[1:]) * np.abs(w[1:])**(self.p-1)
                    w -= rate * grad
                    if l1_total:
                        v = w[1:]
                        w[1:] = np.sign(v) * np.maximum(np.abs(v) - rate*l1_total, 0)
                    if epoch >= 10:
                        avg += w
                        count += 1
                self.history_.append((epoch, float(np.mean((A @ w - y)**2))))
            if count:
                w = avg / count
        else:
            raise ValueError('method: analytic, gd, sgd')

        self.intercept_ = float(w[0])
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def mse(y, pred):
    return float(np.mean((np.asarray(y) - pred) ** 2))


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y) - pred)))


def r2(y, pred):
    y = np.asarray(y)
    tss = np.sum((y - y.mean()) ** 2)
    if len(y) < 2:
        return float('nan')
    return float(1 - np.sum((y - pred) ** 2) / tss) if tss else float(np.allclose(y, pred))


def mape(y, pred):
    y = np.asarray(y)
    return float(np.mean(np.abs(y - pred) / np.maximum(np.abs(y), np.finfo(float).eps)))


def kfold(n, k=5, seed=42):
    if not 2 <= k <= n:
        raise ValueError('Должно быть 2 <= k <= n')
    order = np.random.RandomState(seed).permutation(n)
    for valid in np.array_split(order, k):
        fit = np.setdiff1d(np.arange(n), valid)
        yield fit, valid


def loo(n):
    for i in range(n):
        fit = np.r_[0:i, i+1:n]
        yield fit, np.array([i])
