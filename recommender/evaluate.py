from sklearn.model_selection import KFold

def cross_validate(model, X, y):
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    maes = []

    for train, test in folds.split(X):
        model.fit(X.iloc[train], y.iloc[train])
        predictions = model.predict(X.iloc[test])
        errors = y.iloc[test] - predictions
        maes.append(errors.abs().mean())

    return maes