import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

def evaluate_lstm(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict(X_test).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\nThreshold = {threshold}")
    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

