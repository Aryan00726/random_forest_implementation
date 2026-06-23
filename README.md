# Random Forest from Scratch (NumPy & Matplotlib)

A from-first-principles implementation of a Random Forest Classifier and Regressor in Python, using ONLY **NumPy** and **Matplotlib** for the core modeling, analysis, and visualization.

This project is designed to demonstrate how ensemble learning achieves variance reduction through **Bootstrap Aggregation (Bagging)** and **Random Feature Subsetting**.

---

## Key Machine Learning Concepts Implemented

### 1. CART Decision Trees (`decision_tree.py`)
At the core of the forest is a custom Classification and Regression Tree (CART) implementation supporting:
*   **Classification Criteria**: Gini Impurity or Shannon Entropy.
*   **Regression Criteria**: Variance Reduction (equivalent to minimizing Mean Squared Error).
*   **Node Splitting & Feature Bagging**: Selects a random subset of features (size controlled by `max_features`) at *each individual split* rather than once per tree. This ensures splits are diverse and decorrelated.
*   **Stopping Constraints**: `max_depth`, `min_samples_split`, and `min_samples_leaf` to prevent individual trees from growing excessively complex.

### 2. Bootstrap Aggregation (Bagging) (`random_forest.py`)
Each tree is fitted on a bootstrap sample (drawn with replacement from the training set, matching training sample size $N$). Because we sample with replacement:
*   The probability of any single training row not being selected is:
    $$\lim_{N \to \infty} \left(1 - \frac{1}{N}\right)^N = e^{-1} \approx 0.368$$
*   Roughly **36.8%** of the training data is left out of each tree's bootstrap sample. These are the **Out-Of-Bag (OOB)** samples.

### 3. Out-Of-Bag (OOB) Validation
Since OOB samples were never shown to specific trees during training, they serve as a built-in validation set. For each training sample, we collect predictions from only the trees that did *not* see it.
*   **Classifier OOB Score**: Majority vote accuracy.
*   **Regressor OOB Score**: Mean prediction $R^2$ coefficient of determination.
This provides a generalization score without using a separate cross-validation set.

### 4. Mean Decrease in Impurity (MDI) Feature Importance
Feature importance is calculated by summing the impurity reduction (weighted by sample fraction) for all splits on a given feature, averaged across all trees:
$$\text{Importance}(f) = \frac{1}{T} \sum_{t=1}^{T} \sum_{n \in \text{splits on } f} \frac{N_n}{N_{\text{total}}} \left( I(parent) - \frac{N_{left}}{N_n} I(left) - \frac{N_{right}}{N_n} I(right) \right)$$
These scores are normalized so that they sum to 1.0.

---

## File Structure

*   `decision_tree.py`: The CART decision tree base learner (contains `Node` and `DecisionTree` classes).
*   `random_forest.py`: The forest logic (contains `BaseRandomForest`, `RandomForestClassifier`, and `RandomForestRegressor` classes).
*   `utils.py`: Custom metrics (`accuracy_score`, `mean_squared_error`, `r2_score`) and custom `train_test_split` helper.
*   `visualize.py`: Matplotlib plotting code.
*   `main.py`: Interactive demo script running classification (Iris) and regression (Diabetes) pipelines.
*   `plots/`: Directory where output visualizations are stored.

---

## Running the Code

To run the demo script end-to-end and generate the visualizations, run the following command:

```bash
python main.py
```

---

## Understanding the Visualizations

All generated plots are saved inside the `plots/` folder as high-resolution PNGs:

### A. OOB Score Convergence (`a_oob_convergence.png`)
*   **What it shows**: Out-of-Bag validation accuracy plotted against the number of trees ($n\_estimators$).
*   **ML Rationale**: As more trees are added to the forest, the aggregated OOB prediction stabilizes, showing convergence. The performance curve rises rapidly and then flattens out, showing that after a certain number of estimators, adding more trees yields diminishing returns (but does not cause overfitting).

### B. Variance Comparison Boxplot (`b_variance_comparison.png`)
*   **What it shows**: Comparison of test accuracies across 20 distinct random seeds (different train-test splits) for a Single Decision Tree vs. a Random Forest.
*   **ML Rationale**: A single decision tree has high variance—its test accuracy fluctuates wildly depending on the specific split of the training data. The Random Forest box plot is much narrower, with a significantly lower standard deviation and higher average performance. This visually demonstrates the **variance reduction** achieved by ensembling.

### C. Feature Importance Bar Chart (`c_feature_importance.png`)
*   **What it shows**: Horizontal bar chart of relative MDI feature importances for the Iris dataset.
*   **ML Rationale**: Identifies which features are most useful for making high-quality splits. For Iris, petal width and petal length typically dominate, reflecting their strong discriminative power in the underlying biology of the dataset.

### D. Train vs. Test Performance (`d_train_test_overfitting.png`)
*   **What it shows**: Training set accuracy and test set accuracy plotted as a function of the number of trees ($n\_estimators$).
*   **ML Rationale**: Demonstrates that while individual trees can fit the training set perfectly (100% accuracy), the test accuracy of the forest converges and generalizes well. Unlike single models, a Random Forest's test score does not degrade as we add more trees; the ensemble average naturally limits overfitting.
