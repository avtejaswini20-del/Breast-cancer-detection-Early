# evaluate.py

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    TP = cm[0, 0]
    TN = cm[1, 1]
    FP = cm[0, 1]
    FN = cm[1, 0]
    acc = (TP + TN) / cm.sum()

    print(f"\n--- {name} ---")
    print("Confusion matrix:\n", cm)
    print(f"Testing accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"sklearn accuracy : {accuracy_score(y_test, y_pred):.4f}")