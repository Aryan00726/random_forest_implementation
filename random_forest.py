import numpy as np
from decision_tree import DecisionTree
from utils import r2_score

class BaseRandomForest:

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, 
                 min_samples_leaf=1, max_features=None, bootstrap=True, 
                 random_state=None, criterion='gini'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.criterion = criterion

        self.estimators_ = []
        self.oob_score_ = None
        self.oob_predictions_ = None
        self.oob_indices_list_ = []

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        self.n_features_ = n_features

        if self.random_state is not None:
            np.random.seed(self.random_state)

        seeds = np.random.randint(0, 1000000, size=self.n_estimators)

        self.estimators_ = []
        self.oob_indices_list_ = []

        for t in range(self.n_estimators):

            np.random.seed(seeds[t])

            tree = DecisionTree(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seeds[t]
            )

            if self.bootstrap:

                bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)

                unique_indices = np.unique(bootstrap_indices)
                oob_indices = np.setdiff1d(np.arange(n_samples), unique_indices)

                X_sample = X[bootstrap_indices]
                y_sample = y[bootstrap_indices]
            else:

                X_sample = X
                y_sample = y
                oob_indices = np.array([])

            tree.fit(X_sample, y_sample)
            self.estimators_.append(tree)
            self.oob_indices_list_.append(oob_indices)

        if self.bootstrap:
            self._compute_oob_score(X, y)

        return self

    def _compute_oob_score(self, X, y):

        n_samples = X.shape[0]

        oob_preds = [[] for _ in range(n_samples)]

        for t, tree in enumerate(self.estimators_):
            oob_indices = self.oob_indices_list_[t]
            if len(oob_indices) == 0:
                continue

            preds = tree.predict(X[oob_indices])
            for local_idx, global_idx in enumerate(oob_indices):
                oob_preds[global_idx].append(preds[local_idx])

        aggregated_preds = []
        valid_indices = []

        for i in range(n_samples):
            preds_for_sample = oob_preds[i]
            if len(preds_for_sample) > 0:
                valid_indices.append(i)
                aggregated_preds.append(self._aggregate_oob(preds_for_sample))

        if len(valid_indices) == 0:
            self.oob_score_ = 0.0
            return

        aggregated_preds = np.array(aggregated_preds)
        y_valid = y[valid_indices]

        if self.criterion in ('variance', 'mse'):
            self.oob_predictions_ = np.full(n_samples, np.nan)
        else:
            self.oob_predictions_ = [None] * n_samples

        for idx, global_idx in enumerate(valid_indices):
            self.oob_predictions_[global_idx] = aggregated_preds[idx]

        self.oob_score_ = self._evaluate_oob(y_valid, aggregated_preds)

    def predict(self, X):

        X = np.asarray(X, dtype=np.float64)
        if len(self.estimators_) == 0:
            raise ValueError("Forest has not been fitted yet.")

        all_preds = np.array([tree.predict(X) for tree in self.estimators_])
        return self._aggregate_predictions(all_preds)

    @property
    def feature_importances_(self):

        if len(self.estimators_) == 0:
            raise ValueError("Forest has not been fitted yet.")

        importances = np.zeros(self.n_features_, dtype=np.float64)
        for tree in self.estimators_:
            importances += tree.compute_feature_importances(self.n_features_)

        total_imp = np.sum(importances)
        if total_imp > 0:
            importances = importances / total_imp

        return importances

    def _aggregate_oob(self, predictions):
        raise NotImplementedError("Subclasses must implement _aggregate_oob")

    def _evaluate_oob(self, y_true, y_pred):
        raise NotImplementedError("Subclasses must implement _evaluate_oob")

    def _aggregate_predictions(self, all_preds):
        raise NotImplementedError("Subclasses must implement _aggregate_predictions")

class RandomForestClassifier(BaseRandomForest):

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, 
                 min_samples_leaf=1, max_features='sqrt', bootstrap=True, 
                 random_state=None, criterion='gini'):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            criterion=criterion
        )

    def _aggregate_oob(self, predictions):

        vals, counts = np.unique(predictions, return_counts=True)
        return vals[np.argmax(counts)]

    def _evaluate_oob(self, y_true, y_pred):

        return np.mean(y_true == y_pred)

    def _aggregate_predictions(self, all_preds):

        n_samples = all_preds.shape[1]
        preds = []
        for i in range(n_samples):
            sample_preds = all_preds[:, i]
            vals, counts = np.unique(sample_preds, return_counts=True)
            preds.append(vals[np.argmax(counts)])
        return np.array(preds)

class RandomForestRegressor(BaseRandomForest):

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, 
                 min_samples_leaf=1, max_features='third', bootstrap=True, 
                 random_state=None, criterion='variance'):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            criterion=criterion
        )

    def _aggregate_oob(self, predictions):

        return np.mean(predictions)

    def _evaluate_oob(self, y_true, y_pred):

        return r2_score(y_true, y_pred)

    def _aggregate_predictions(self, all_preds):

        return np.mean(all_preds, axis=0)
