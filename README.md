# Breast Cancer Tumor Classification using K-Nearest Neighbors (KNN)

A K-Nearest Neighbors classifier that predicts whether a breast tumor is **malignant (M)** or **benign (B)** from diagnostic measurements of cell nuclei.

> **Note:** This is an educational machine learning project and is not a medical diagnostic tool.

## Objective

Build and evaluate a KNN classification model for tumor diagnosis, with a focus on recall for the malignant class, since missing a malignant case (a false negative) is the costliest error in a medical setting.

## Dataset

- **Source:** [Kaggle: Breast Cancer Wisconsin (Diagnostic) Data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Target variable:** `diagnosis` (M = malignant, B = benign)
- **Features:** 30 numerical measurements computed from digitized images of cell nuclei (for example radius, texture, area, smoothness)

## Methodology

### 1. Data Understanding and Loading
- Loaded the dataset with pandas.
- Identified the target variable (`diagnosis`) and the 30 numerical features.

### 2. Preprocessing
- Removed unnecessary columns: `id` and the empty `Unnamed: 32` column.
- Encoded the target labels: malignant = 1, benign = 0.
- Split the data into 80% training and 20% testing sets.
- **Feature scaling:** standardized features with `StandardScaler` (mean 0, standard deviation 1). This matters for KNN because it relies on distances: features with large ranges, such as cell area, would otherwise dominate features with small ranges, such as smoothness.

### 3. Model Development
- Trained a `KNeighborsClassifier` with `K = 5` on the scaled training data.

### 4. Evaluation
- Generated predictions on the test set.
- Evaluated with accuracy, precision, recall, F1-score, and a confusion matrix heatmap.

## Results

| Metric | Value |
|---|---|
| Accuracy | `<your value>` |
| Precision | `<your value>` |
| Recall (malignant) | `<your value>` |
| F1-score | `<your value>` |

<!-- Add your confusion matrix: ![Confusion Matrix](./confusion_matrix.png) -->

**Observations**
- Recall on the malignant class is the most important metric here, because a false negative means a malignant tumor is classified as benign.
- The confusion matrix shows how well the model separates the two classes and where the misclassifications occur.

## Key Takeaways

- **Feature scaling is essential for KNN.** The algorithm computes Euclidean distances between points, so unscaled features with large numeric ranges would dominate the result.
- Distance-based models can perform well on well-separated, low-sample datasets like this one without a complex training procedure.

## Limitations

- **Lazy learner:** KNN does not learn a model during training; it stores the whole training set and computes distances to every record at prediction time. This makes prediction slower and more memory-intensive on large datasets.
- **Untuned K:** the value K = 5 was fixed rather than selected by validation.
- **Small dataset:** the dataset has under 600 records, so results from a single train/test split can vary.

## Future Work

- Tune K with cross-validation and compare Euclidean and other distance metrics.
- Show the effect of scaling by comparing results with and without `StandardScaler`.
- Compare against Logistic Regression, SVM, and Random Forest.
- Adjust the decision threshold or use class weights to push recall higher.

## Tech Stack

Python, pandas, scikit-learn, Matplotlib, Seaborn

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install pandas scikit-learn matplotlib seaborn
jupyter notebook
```

Download the dataset from the Kaggle link above and place it in the project folder before running the notebook.
