# build_models.py

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def build_models(X_train, y_train):
    # 1. Logistic Regression
    log = LogisticRegression(random_state=0, max_iter=500)
    log.fit(X_train, y_train)

    # 2. Decision Tree
    tree = DecisionTreeClassifier(criterion='entropy', random_state=0)
    tree.fit(X_train, y_train)

    # 3. Random Forest
    forest = RandomForestClassifier(
        n_estimators=10, criterion='entropy', random_state=0, n_jobs=-1
    )
    forest.fit(X_train, y_train)

    # Training accuracies
    print("\n=== Training accuracies ===")
    print(f"Logistic Regression : {log.score(X_train, y_train):.4f}")
    print(f"Decision Tree       : {tree.score(X_train, y_train):.4f}")
    print(f"Random Forest       : {forest.score(X_train, y_train):.4f}")

    return log, tree, forest