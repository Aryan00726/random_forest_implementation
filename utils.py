import numpy as np

def train_test_split(X, y, test_size=0.2, random_state=None, stratify=None):

    if random_state is not None:
        np.random.seed(random_state)

    n_samples = X.shape[0]

    if stratify is not None:

        classes, class_counts = np.unique(stratify, return_counts=True)
        train_idxs = []
        test_idxs = []

        for c in classes:
            class_idxs = np.where(stratify == c)[0]

            np.random.shuffle(class_idxs)

            c_test_count = int(np.round(len(class_idxs) * test_size))
            if c_test_count == 0 and len(class_idxs) > 1:
                c_test_count = 1

            test_idxs.extend(class_idxs[:c_test_count])
            train_idxs.extend(class_idxs[c_test_count:])

        train_idxs = np.array(train_idxs)
        test_idxs = np.array(test_idxs)

        np.random.shuffle(train_idxs)
        np.random.shuffle(test_idxs)
    else:

        idxs = np.arange(n_samples)
        np.random.shuffle(idxs)

        n_test = int(np.round(n_samples * test_size))
        test_idxs = idxs[:n_test]
        train_idxs = idxs[n_test:]

    return X[train_idxs], X[test_idxs], y[train_idxs], y[test_idxs]

def accuracy_score(y_true, y_pred):

    if len(y_true) == 0:
        return 0.0
    return np.mean(y_true == y_pred)

def mean_squared_error(y_true, y_pred):

    if len(y_true) == 0:
        return 0.0
    return np.mean((y_true - y_pred) ** 2)

def r2_score(y_true, y_pred):

    if len(y_true) == 0:
        return 0.0
    y_mean = np.mean(y_true)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)
