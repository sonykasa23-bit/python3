import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# ===============================
# 2. Upload dataset
# ===============================

df = pd.read_csv("dataset_med.csv")
print("Dataset shape:", df.shape)
df.head()
target_col = "survived"  # adjust if name differs

# Drop unnecessary columns
columns_to_drop = ['id', 'diagnosis_date', 'end_treatment_date']
existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
# Ensure target_col is not in columns to drop
if target_col in existing_columns_to_drop:
    existing_columns_to_drop.remove(target_col)

X = df.drop(columns=existing_columns_to_drop + [target_col], errors='ignore')
y = (df[target_col] != 0).astype(int)   # convert yes/no or 0/1

# Identify feature types
numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object','category','bool']).columns.tolist()

# Move low-cardinality numeric features to categorical
for col in numeric_features.copy():
    if X[col].nunique() <= 10:
        categorical_features.append(col)
        numeric_features.remove(col)

# Transformers
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])
target_col = "survived"  # adjust if name differs

# Drop unnecessary columns
columns_to_drop = ['id', 'diagnosis_date', 'end_treatment_date']
existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
# Ensure target_col is not in columns to drop
if target_col in existing_columns_to_drop:
    existing_columns_to_drop.remove(target_col)

X = df.drop(columns=existing_columns_to_drop + [target_col], errors='ignore')
y = (df[target_col] != 0).astype(int)   # convert yes/no or 0/1

# Identify feature types
numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object','category','bool']).columns.tolist()

# Move low-cardinality numeric features to categorical
for col in numeric_features.copy():
    if X[col].nunique() <= 10:
        categorical_features.append(col)
        numeric_features.remove(col)

# Transformers
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = Pipeline([
    ('preproc', preprocessor),
    ('rf', RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

clf.fit(X_train, y_train)

# ===============================
# 5. Evaluate
# ===============================
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
