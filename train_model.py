import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib
import os

DATASET = 'Dataset/Exam_Score_Prediction.csv'
FOLDER_MODEL = 'Models'
RANDOM_STATE = 42 


try:
    df = pd.read_csv(DATASET, sep=';')
except FileNotFoundError:
    print(f"File {DATASET} tidak ditemukan.")
    exit()

if 'student_id' in df.columns:
    df = df.drop('student_id', axis=1)

if 'status_kelulusan' not in df.columns:
    df["status_kelulusan"] = (df["exam_score"] >= 70).astype(int)

if 'exam_score' in df.columns:
    df = df.drop(columns=["exam_score"])

X = df.drop('status_kelulusan', axis=1)
y = df['status_kelulusan']

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

print(f"Fitur Numerik: {num_cols}")
print(f"Fitur Kategori: {cat_cols}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop"
)

pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=2000, solver="liblinear", random_state=RANDOM_STATE))
])

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__penalty": ["l1", "l2"]
}

grid = GridSearchCV(
    pipe,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print(f"Training Selesai")
print(f"Best Params: {grid.best_params_}")
print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")

if not os.path.exists(FOLDER_MODEL):
    os.makedirs(FOLDER_MODEL)

joblib.dump(best_model, os.path.join(FOLDER_MODEL, 'pipeline_kelulusan.pkl'))

meta = {
    "key_num_features": ["study_hours", "class_attendance", "sleep_hours"],
    "key_cat_features": ["sleep_quality", "internet_access", "exam_difficulty"],
    
    "all_num_cols": num_cols,
    "all_cat_cols": cat_cols,
    
    "num_defaults": {c: float(X_train[c].median()) for c in num_cols},
    "cat_defaults": {c: str(X_train[c].mode()[0]) for c in cat_cols},

    "cat_options": {
        c: sorted([str(x) for x in X[c].dropna().unique().tolist()])
        for c in cat_cols 
    }
}

joblib.dump(meta, os.path.join(FOLDER_MODEL, 'meta_kelulusan.pkl'))

print(f"\nModel dan Metadata tersimpan di '{FOLDER_MODEL}'.")