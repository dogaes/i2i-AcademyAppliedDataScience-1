# Applied Data Science: Classification Pipeline

A Python pipeline that loads a real-world medical dataset, cleans it, scales features, trains multiple scikit-learn classifiers on identical data splits, and compares their performance.

## Dataset

**Haberman's Survival Data Set** — a real clinical study conducted 1958–1970 at the University of Chicago's Billings Hospital, tracking 306 patients who underwent surgery for breast cancer.

- **Task:** predict whether a patient survived 5+ years after surgery (a *prognosis* task, distinct from the more common tumor *diagnosis* datasets)
- **Features:** age at time of operation, year of operation, number of positive axillary lymph nodes
- **Target:** survival status (survived 5+ years / died within 5 years)
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/43/haberman+s+survival), mirrored as CSV at `raw.githubusercontent.com/jbrownlee/Datasets`

## Pipeline

1. **Load** the dataset directly from its source URL
2. **Clean** the data — checks for missing values and duplicate records (this dataset has 17 genuine duplicates, which are removed)
3. **Scale** features with `StandardScaler` and split into train/test sets (stratified, since the classes are imbalanced: ~74% survived vs. ~26% died)
4. **Train** three classifiers on the identical training data:
   - Logistic Regression
   - Random Forest
   - Support Vector Machine (RBF kernel)
5. **Evaluate** each model on the same held-out test set — prints Accuracy Score, Confusion Matrix, and a full classification report
6. **Compare** results and discuss why the winning model performed best on this dataset

## Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 68.97% |
| Random Forest | 67.24% |
| SVM (RBF) | 65.52% |

Logistic Regression came out slightly ahead — see the conclusion at the bottom of the script for the full discussion of why (small sample size, weak/coarse features, and a fairly linear relationship between lymph node count and survival all favor a simpler model).


## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- certifi


<img width="588" height="715" alt="Screenshot 2026-07-03 at 6 55 09 PM" src="https://github.com/user-attachments/assets/fe65ecf4-309d-4a76-8cb6-12b75f69906b" />
<img width="589" height="716" alt="Screenshot 2026-07-03 at 6 55 52 PM" src="https://github.com/user-attachments/assets/68eeca09-6a30-4df9-a8ab-2c8aaa173017" />

