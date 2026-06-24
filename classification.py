import numpy as np
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score


class KNN:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X_test):
        predictions = []

        for test_point in X_test:

            distances = []

            for train_point in self.X_train:
                distance = self.euclidean_distance(
                    test_point,
                    train_point
                )
                distances.append(distance)

            nearest_indices = np.argsort(distances)[:self.k]

            nearest_labels = [
                self.y_train[i]
                for i in nearest_indices
            ]

            most_common_label = Counter(
                nearest_labels
            ).most_common(1)[0][0]

            predictions.append(most_common_label)

        return np.array(predictions)


iris = load_iris()

X = iris.data
y = iris.target


print("Dataset Shape:", X.shape)
print("Classes:", iris.target_names)
print()

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = KNN(k=5)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
matrix = confusion_matrix(y_test, predictions)
report = classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
)
f1 = f1_score(
    y_test,
    predictions,
    average="weighted"
)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(report)

print("Weighted F1 Score:", round(f1, 4))