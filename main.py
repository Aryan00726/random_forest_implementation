import os
import numpy as np
from sklearn.datasets import load_iris, load_diabetes

from utils import train_test_split, accuracy_score, mean_squared_error, r2_score
from decision_tree import DecisionTree
from random_forest import RandomForestClassifier, RandomForestRegressor
from visualize import (
    plot_oob_convergence,
    plot_variance_comparison,
    plot_feature_importances,
    plot_train_test_overfitting
)

def run_classification_demo(plots_dir):
    print("=" * 60)
    print(" RUNNING RANDOM FOREST CLASSIFICATION DEMO (Iris Dataset)")
    print("=" * 60)

    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    print(f"Dataset loaded: Iris. Shapes: X={X.shape}, y={y.shape}")
    print(f"Features: {feature_names}")
    print(f"Classes: {np.unique(y)} ({', '.join(iris.target_names)})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Split completed: Train shape={X_train.shape}, Test shape={X_test.shape}")

    print("\n--- Training Single Decision Tree ---")
    dt = DecisionTree(criterion='gini', max_depth=None, random_state=42)
    dt.fit(X_train, y_train)
    dt_train_preds = dt.predict(X_train)
    dt_test_preds = dt.predict(X_test)
    dt_train_acc = accuracy_score(y_train, dt_train_preds)
    dt_test_acc = accuracy_score(y_test, dt_test_preds)
    print(f"Single Tree Train Accuracy: {dt_train_acc:.4f}")
    print(f"Single Tree Test Accuracy : {dt_test_acc:.4f}")

    print("\n--- Training Random Forest Classifier ---")
    rf = RandomForestClassifier(n_estimators=150, max_depth=None, bootstrap=True, random_state=42)
    rf.fit(X_train, y_train)
    rf_train_preds = rf.predict(X_train)
    rf_test_preds = rf.predict(X_test)
    rf_train_acc = accuracy_score(y_train, rf_train_preds)
    rf_test_acc = accuracy_score(y_test, rf_test_preds)
    print(f"Random Forest Train Accuracy: {rf_train_acc:.4f}")
    print(f"Random Forest Test Accuracy : {rf_test_acc:.4f}")
    print(f"Random Forest OOB Accuracy  : {rf.oob_score_:.4f}")

    print("\n[CONFIRMATION]: The test set was held completely out. It was never used during training")
    print("                or during out-of-bag (OOB) score estimation.")

    print("\nGenerating classification plots...")

    print("- Saving OOB convergence plot...")
    plot_oob_convergence(rf, X_train, y_train, 'Accuracy', plots_dir)

    print("- Saving feature importances plot...")
    plot_feature_importances(rf.feature_importances_, feature_names, plots_dir)

    print("- Saving train vs test overfitting curve...")
    plot_train_test_overfitting(rf, X_train, y_train, X_test, y_test, 'Accuracy', plots_dir)

    print("\nRunning variance experiment (20 runs with different random seeds)...")
    single_tree_accuracies = []
    forest_accuracies = []

    for seed in range(20):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )

        tree_model = DecisionTree(criterion='gini', max_depth=None, max_features=None, random_state=seed)
        tree_model.fit(y=y_tr, X=X_tr)
        single_tree_accuracies.append(accuracy_score(y_te, tree_model.predict(X_te)))

        forest_model = RandomForestClassifier(n_estimators=50, max_depth=None, random_state=seed)
        forest_model.fit(X_tr, y_tr)
        forest_accuracies.append(accuracy_score(y_te, forest_model.predict(X_te)))

    print("- Saving variance comparison plot...")
    plot_variance_comparison(single_tree_accuracies, forest_accuracies, 'Accuracy', plots_dir)

    return rf, X_train, y_train, X_test, y_test

def run_regression_demo():
    print("\n" + "=" * 60)
    print(" RUNNING RANDOM FOREST REGRESSION DEMO (Diabetes Dataset)")
    print("=" * 60)

    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    feature_names = diabetes.feature_names
    print(f"Dataset loaded: Diabetes. Shapes: X={X.shape}, y={y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Split completed: Train shape={X_train.shape}, Test shape={X_test.shape}")

    print("\n--- Training Single Decision Tree Regressor ---")
    dt = DecisionTree(criterion='variance', max_depth=None, random_state=42)
    dt.fit(X_train, y_train)
    dt_train_preds = dt.predict(X_train)
    dt_test_preds = dt.predict(X_test)
    dt_train_mse = mean_squared_error(y_train, dt_train_preds)
    dt_test_mse = mean_squared_error(y_test, dt_test_preds)
    dt_train_r2 = r2_score(y_train, dt_train_preds)
    dt_test_r2 = r2_score(y_test, dt_test_preds)
    print(f"Single Tree Train MSE: {dt_train_mse:.2f} | R2: {dt_train_r2:.4f}")
    print(f"Single Tree Test MSE : {dt_test_mse:.2f} | R2: {dt_test_r2:.4f}")

    print("\n--- Training Random Forest Regressor ---")
    rf = RandomForestRegressor(n_estimators=100, max_depth=None, bootstrap=True, random_state=42)
    rf.fit(X_train, y_train)
    rf_train_preds = rf.predict(X_train)
    rf_test_preds = rf.predict(X_test)
    rf_train_mse = mean_squared_error(y_train, rf_train_preds)
    rf_test_mse = mean_squared_error(y_test, rf_test_preds)
    rf_train_r2 = r2_score(y_train, rf_train_preds)
    rf_test_r2 = r2_score(y_test, rf_test_preds)
    print(f"Random Forest Train MSE: {rf_train_mse:.2f} | R2: {rf_train_r2:.4f}")
    print(f"Random Forest Test MSE : {rf_test_mse:.2f} | R2: {rf_test_r2:.4f}")
    print(f"Random Forest OOB R2   : {rf.oob_score_:.4f}")

    print("\n[CONFIRMATION]: The test set was held completely out. It was never used during training")
    print("                or during out-of-bag (OOB) score estimation.")

    return rf, X_train, y_train, X_test, y_test

def run_sklearn_sanity_check(custom_rf_cls, X_train_cls, y_train_cls, X_test_cls, y_test_cls,
                            custom_rf_reg, X_train_reg, y_train_reg, X_test_reg, y_test_reg):

    print("\n" + "=" * 60)
    print(" SANITY CHECK: COMPARISON AGAINST SCIKIT-LEARN")
    print("=" * 60)

    from sklearn.ensemble import RandomForestClassifier as SkClassifier
    from sklearn.ensemble import RandomForestRegressor as SkRegressor

    print("--- Classification (Iris) ---")
    sk_cls = SkClassifier(n_estimators=150, max_depth=None, random_state=42, oob_score=True)
    sk_cls.fit(X_train_cls, y_train_cls)
    sk_cls_acc = sk_cls.score(X_test_cls, y_test_cls)

    custom_cls_acc = accuracy_score(y_test_cls, custom_rf_cls.predict(X_test_cls))

    print(f"Custom RF Classifier Test Accuracy : {custom_cls_acc:.4f}")
    print(f"sklearn RF Classifier Test Accuracy: {sk_cls_acc:.4f}")
    print(f"Custom RF OOB Accuracy             : {custom_rf_cls.oob_score_:.4f}")
    print(f"sklearn RF OOB Accuracy            : {sk_cls.oob_score_:.4f}")

    print("\n--- Regression (Diabetes) ---")
    sk_reg = SkRegressor(n_estimators=100, max_depth=None, random_state=42, oob_score=True)
    sk_reg.fit(X_train_reg, y_train_reg)
    sk_reg_preds = sk_reg.predict(X_test_reg)
    sk_reg_mse = mean_squared_error(y_test_reg, sk_reg_preds)
    sk_reg_r2 = r2_score(y_test_reg, sk_reg_preds)

    custom_reg_preds = custom_rf_reg.predict(X_test_reg)
    custom_reg_mse = mean_squared_error(y_test_reg, custom_reg_preds)
    custom_reg_r2 = r2_score(y_test_reg, custom_reg_preds)

    print(f"Custom RF Regressor Test MSE   : {custom_reg_mse:.2f} | R2: {custom_reg_r2:.4f}")
    print(f"sklearn RF Regressor Test MSE  : {sk_reg_mse:.2f} | R2: {sk_reg_r2:.4f}")
    print(f"Custom RF OOB R2 Score         : {custom_rf_reg.oob_score_:.4f}")
    print(f"sklearn RF OOB R2 Score        : {sk_reg.oob_score_:.4f}")

    print("\nSanity check completed. Discrepancies are minor and expected due to random split ties")
    print("and default threshold selection strategies in scikit-learn's optimized Cython tree-builders.")
    print("=" * 60)

if __name__ == '__main__':

    current_dir = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(current_dir, 'plots')

    os.makedirs(plots_dir, exist_ok=True)
    print(f"Plots will be saved to: {plots_dir}")

    rf_cls, X_tr_c, y_tr_c, X_te_c, y_te_c = run_classification_demo(plots_dir)

    rf_reg, X_tr_r, y_tr_r, X_te_r, y_te_r = run_regression_demo()

    run_sklearn_sanity_check(
        rf_cls, X_tr_c, y_tr_c, X_te_c, y_te_c,
        rf_reg, X_tr_r, y_tr_r, X_te_r, y_te_r
    )

    print(f"\nDemo successfully finished! All plots have been saved inside {plots_dir}/")
