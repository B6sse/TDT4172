import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def choose_threshold(model, X, y, val_size=0.2, random_state=42, thr_grid=None):
    """
    Splitter i (subtrain, val) og trener modell på subtrain og finn beste terskel på val.
    """
    if thr_grid is None:
        thr_grid = np.linspace(0.3, 0.7, 41)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=y
    )

    model.fit(X_tr, y_tr)
    p_val = model.predict_proba(X_val)

    best_thr, best_acc = 0.5, 0.0
    for thr in thr_grid:
        yhat = (p_val >= thr).astype(int)
        acc = accuracy_score(y_val, yhat)
        if acc > best_acc:
            best_acc, best_thr = acc, thr

    return best_thr, best_acc