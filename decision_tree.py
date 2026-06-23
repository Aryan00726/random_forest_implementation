import numpy as np

class Node:

    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, *, 
                 value=None, impurity=None, n_samples=None, impurity_reduction=0.0):

        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right

        self.value = value

        self.impurity = impurity
        self.n_samples = n_samples
        self.impurity_reduction = impurity_reduction

    def is_leaf(self):

        return self.value is not None

class DecisionTree:

    def __init__(self, criterion='gini', max_depth=None, min_samples_split=2, 
                 min_samples_leaf=1, max_features=None, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root = None

    def fit(self, X, y):

        if self.random_state is not None:
            np.random.seed(self.random_state)

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.n_features_ = X.shape[1]
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):

        n_samples, n_features = X.shape

        curr_impurity = self._calculate_impurity(y)

        if (self.max_depth is not None and depth >= self.max_depth) or \
           (n_samples < self.min_samples_split) or \
           (curr_impurity == 0.0) or \
           (np.all(y == y[0])):
            return Node(value=self._leaf_value(y), impurity=curr_impurity, n_samples=n_samples)

        feat_idxs = np.arange(n_features)
        if self.max_features is not None:
            n_features_to_select = self._get_n_features_to_split(n_features)
            feat_idxs = np.random.choice(n_features, size=n_features_to_select, replace=False)

        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_idxs, curr_impurity)

        if best_gain <= 0.0 or best_feat is None:
            return Node(value=self._leaf_value(y), impurity=curr_impurity, n_samples=n_samples)

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        left_n = left_child.n_samples
        left_imp = left_child.impurity
        right_n = right_child.n_samples
        right_imp = right_child.impurity

        impurity_reduction = (n_samples * curr_impurity) - (left_n * left_imp + right_n * right_imp)

        return Node(feature_idx=best_feat,
                    threshold=best_thresh,
                    left=left_child,
                    right=right_child,
                    impurity=curr_impurity,
                    n_samples=n_samples,
                    impurity_reduction=impurity_reduction)

    def _best_split(self, X, y, feat_idxs, parent_impurity):

        best_gain = -1.0
        best_feat = None
        best_thresh = None

        for feat in feat_idxs:
            X_column = X[:, feat]
            thresholds = np.unique(X_column)

            if len(thresholds) > 100:
                thresholds = np.percentile(X_column, np.arange(1, 100, 2))
                thresholds = np.unique(thresholds)

            for thresh in thresholds:
                left_mask = X_column <= thresh
                right_mask = ~left_mask

                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)

                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                left_imp = self._calculate_impurity(y[left_mask])
                right_imp = self._calculate_impurity(y[right_mask])

                n_total = n_left + n_right
                gain = parent_impurity - ((n_left / n_total) * left_imp + (n_right / n_total) * right_imp)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        return best_feat, best_thresh, best_gain

    def _calculate_impurity(self, y):

        n = len(y)
        if n <= 1:
            return 0.0

        if self.criterion in ('gini', 'entropy'):
            _, counts = np.unique(y, return_counts=True)
            probs = counts / n
            if self.criterion == 'gini':
                return 1.0 - np.sum(probs ** 2)
            else:
                probs = probs[probs > 0]
                return -np.sum(probs * np.log2(probs))
        elif self.criterion in ('variance', 'mse'):
            return np.var(y)
        else:
            raise ValueError(f"Unsupported impurity criterion: {self.criterion}")

    def _leaf_value(self, y):

        if self.criterion in ('gini', 'entropy'):

            vals, counts = np.unique(y, return_counts=True)
            return vals[np.argmax(counts)]
        else:

            return np.mean(y)

    def _get_n_features_to_split(self, n_features):

        if self.max_features is None:
            return n_features
        elif isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        elif isinstance(self.max_features, float):
            return max(1, int(np.floor(self.max_features * n_features)))
        elif self.max_features == 'sqrt':
            return max(1, int(np.floor(np.sqrt(n_features))))
        elif self.max_features == 'log2':
            return max(1, int(np.floor(np.log2(n_features))))
        elif self.max_features == 'third':
            return max(1, int(np.floor(n_features / 3.0)))
        else:
            raise ValueError(f"Unknown max_features specification: {self.max_features}")

    def predict(self, X):

        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_row(self.root, x) for x in X])

    def _predict_row(self, node, x):

        if node.is_leaf():
            return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._predict_row(node.left, x)
        else:
            return self._predict_row(node.right, x)

    def compute_feature_importances(self, n_features):

        importances = np.zeros(n_features, dtype=np.float64)

        def traverse(node):
            if node is None or node.is_leaf():
                return
            if node.feature_idx is not None:
                importances[node.feature_idx] += node.impurity_reduction
            traverse(node.left)
            traverse(node.right)

        traverse(self.root)
        return importances
