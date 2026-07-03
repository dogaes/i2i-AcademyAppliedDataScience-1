import io
import ssl
import urllib.request
import numpy as np
import pandas as pd
import certifi

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# load the dataset
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/haberman.csv"

# create an SSL context to handle certificate verification
ssl_context = ssl.create_default_context(cafile=certifi.where())
with urllib.request.urlopen(DATA_URL, context=ssl_context) as response:
    csv_text = response.read().decode("utf-8)")

# define column names and load the dataset into a pandas DataFrame
column_names = ["age", "operation_year", "positive_axillary_nodes", "survival_status"]
df = pd.read_csv(io.StringIO(csv_text), header=None, names=column_names)

print("-" * 80)
print("STEP 1: DATASET LOADED")
print("-" * 80)
print(f"Shape: {df.shape}")
print(f"Class balance (1=survived 5+ yrs, 2=died within 5 yrs):")
print(df["survival_status"].value_counts())
print()

# clean the data
print("-" * 80)
print("STEP 2: DATA CLEANING")
print("-" * 80)

# check for missing values and duplicates
missing_values = df.isnull().sum().sum()
duplicate_rows = df.duplicated().sum()
print(f"Missing values in dataset: {missing_values}")
print(f"Duplicate rows in dataset: {duplicate_rows}")

# handle missing values and duplicates
if missing_values > 0:
    df = df.fillna(df.median(numeric_only=True))
if duplicate_rows > 0:
    df = df.drop_duplicates()

# convert survival_status to binary (0=survived, 1=died)
df["survival_status"] = df["survival_status"].map({1: 0, 2: 1})

# check the relabeled target variable
print("\nRelabeled target -> 0 = survived 5+ years, 1 = died within 5 years")
print(df["survival_status"].value_counts())
print("Data confirmed clean and ready for modeling\n")

# feature scaling + training/test split
print("-" * 80)
print("STEP 3: FEATURE SCALING & TRAIN/TEST SPLIT")
print("-" * 80)

# separate features and target variable
x = df.drop(columns=["survival_status"])
y = df["survival_status"]

# standardize the features
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# feature scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)  # fit the scaler on the training data and transform it
x_test_scaled = scaler.transform(x_test)    # transform the test data using the same scaler

# print the number of training and testing samples
print(f"Training samples: {x_train_scaled.shape[0]}")
print(f"Testing samples: {x_test_scaled.shape[0]}")
print("Feature scaled using StandardScaler (mean=0, std=1).\n")

# train multiple models on identical data, evaluate on the same held-out test set
print("-" * 80)
print("STEP 4 & 5: MODEL TRAINING AND EVALUATION")
print("-" * 80)

# define the models to train
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
    "Support Vector Machine (SVM)": SVC(kernel="rbf", random_state=42, class_weight="balanced"), 
}

# evaluate each model and store the results
results = {}
class_names = ["Survived", "Died within 5 yrs"]

# train and evaluate each model
for name, model in models.items():
    # train the model
    model.fit(x_train_scaled, y_train)
    # predict on the test set
    y_pred = model.predict(x_test_scaled)

    # evaluate the model
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {"accuracy": acc, "confusion_matrix": cm}

    print("-" * 80)
    print(f"MODEL: {name}")
    print("-" * 80)
    print(f"Accuracy Score: {acc:.4f} ({acc * 100:.2f}%)")

    # display confusion matrix and classification report
    print("Confusion Matrix (rows = actual, columns = predicted):")
    cm_df = pd.DataFrame(cm, index=[f"Actual: {c}" for c in class_names],
                         columns=[f"Predicted: {c}" for c in class_names])
    print(cm_df.to_string())
    print()
    print("Classiication Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
    print()

# comparison table
print("-" * 80)
print("SUMMARY: MODEL COMPARISON")
print("-" * 80)
summary_df = pd.DataFrame(
    {name: [res["accuracy"]] for name, res in results.items()},
    index=["Accuracy"],
).T.sort_values(by="Accuracy", ascending=False)
print(summary_df.to_string(float_format=lambda x: f"{x:.4f}"))

best_model = summary_df.index[0]
print(f"\nBest performing model: {best_model} "
      f"(Accuracy: {summary_df.iloc[0, 0]:.4f})")



# CONCLUSION
# Haberman's Survival dataset is a small dataset with 306 samples and 3 features. 
# The target variable is binary, indicating whether a patient survived 5 
# or more years after surgery (0) or died within 5 years (1).
# 
#   Logistic Regression : 68.97% accuracy  <-- winner
#   Random Forest        : 67.24% accuracy
#   SVM (RBF)             : 65.52% accuracy
# 
# Logistic Regression was the best performing model on this dataset,
# achieving the highest accuracy of 68.97%.
# 
# This dataset only has 3 features, which may limit the predictive power of the models,
# and only 306 samples, which is a small dataset. Further feature engineering or 
# additional data may improve model performance.
# 
# Logistic Regression is a simple and interpretable model, which may be preferred in 
# medical applications where understanding the relationship between features and outcomes is important.
# 
# This analysis demonstrates the importance of evaluating multiple models on the same dataset and 
# comparing their performance to select the best model for a given task.
