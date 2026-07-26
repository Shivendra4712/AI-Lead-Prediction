import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    LogisticRegression,
    DecisionTreeClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/Lead Scoring.csv")

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# 2. KEEP REQUIRED COLUMNS
# ==========================================

df = df[
    [
        "TotalVisits",
        "Total Time Spent on Website",
        "Page Views Per Visit",
        "Converted"
    ]
]


# ==========================================
# 3. REMOVE MISSING VALUES
# ==========================================

df = df.dropna()

print("\nDataset Shape After Removing Missing Values:")
print(df.shape)


# ==========================================
# 4. FEATURES AND TARGET
# ==========================================

X = df[
    [
        "TotalVisits",
        "Total Time Spent on Website",
        "Page Views Per Visit"
    ]
]

y = df["Converted"]


print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)


# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining Shape:")
print(X_train.shape)

print("\nTesting Shape:")
print(X_test.shape)


# ==========================================
# 6. CREATE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# ==========================================
# 7. TRAIN AND COMPARE MODELS
# ==========================================

best_model = None
best_accuracy = 0
best_model_name = ""


for name, model in models.items():

    print("\n==========================================")
    print(name)
    print("==========================================")

    # Train model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")


    # Confusion Matrix
    print("\nConfusion Matrix:")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print(cm)


    # Classification Report
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )


    # Check Best Model
    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_model_name = name


# ==========================================
# 8. BEST MODEL
# ==========================================

print("\n==========================================")
print("BEST MODEL")
print("==========================================")

print(
    "Best Model:",
    best_model_name
)

print(
    "Best Accuracy:",
    round(best_accuracy * 100, 2),
    "%"
)


# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    "models/lead_model.pkl"
)


print("\n==========================================")
print("MODEL SAVED SUCCESSFULLY!")
print("==========================================")

print(
    "Saved Model:",
    best_model_name
)

print(
    "Accuracy:",
    round(best_accuracy * 100, 2),
    "%"
)
