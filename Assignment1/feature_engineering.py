import numpy as np

def make_features(X, degree=4, use_abs=True, add_radial=True):
    """
    Bygg polynom- og interaksjonsledd for to variabler (x0, x1)
    """
    X = np.asarray(X, dtype=float)
    x0, x1 = X[:, 0], X[:, 1]
    feats = []

    # Alle kombinasjoner x0^i * x1^j med i+j <= degree (uten (0,0))
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            if i == 0 and j == 0:
                continue
            feats.append((x0 ** i) * (x1 ** j))

    if use_abs:
        feats.append(np.abs(x0 - x1))
        feats.append(np.abs(x0 + x1))

    if add_radial:
        feats.append(x0**2 + x1**2)

    return np.column_stack(feats)


def standardize_train_test(X_train, X_test, eps=1e-9):
    """
    Standardiser X_train og X_test med statistikk fra X_train.
    Returnerer X_train_std, X_test_std, (mu, sd) for eventuell bruk senere.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + eps
    return (X_train - mu) / sd, (X_test - mu) / sd, (mu, sd)