import unittest
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, mean_absolute_error


class TestDecisionTree(unittest.TestCase):

    def setUp(self):
        wine = load_wine()
        self.X = wine.data
        self.y = wine.target

    # Test 1: Dataset loading
    def test_dataset_shape(self):
        self.assertEqual(self.X.shape, (178, 13))

    # Test 2: Stratified splitting
    def test_stratified_split(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )

        self.assertEqual(len(X_test), 36)
        self.assertEqual(set(y_train), {0, 1, 2})
        self.assertEqual(set(y_test), {0, 1, 2})

    # Test 3: Model prediction
    def test_model_prediction(self):
        model = DecisionTreeClassifier(
            max_depth=3,
            random_state=42
        )

        model.fit(self.X, self.y)
        predictions = model.predict(self.X)

        self.assertEqual(len(predictions), len(self.y))
        self.assertTrue(set(predictions).issubset({0, 1, 2}))

    # Test 4: Confusion matrix
    def test_confusion_matrix(self):
        model = DecisionTreeClassifier(max_depth=3, random_state=42)
        model.fit(self.X, self.y)

        predictions = model.predict(self.X)
        cm = confusion_matrix(self.y, predictions)

        self.assertEqual(cm.shape, (3, 3))
        self.assertEqual(cm.sum(), 178)

    # Test 5: Regression MAE
    def test_regression_mae(self):
        actual = [10, 20, 30, 40, 50]
        predicted = [12, 18, 33, 37, 50]

        mae = mean_absolute_error(actual, predicted)

        self.assertAlmostEqual(mae, 2.0)

    # Test 6: Empty input boundary
    def test_empty_input(self):
        model = DecisionTreeClassifier()

        with self.assertRaises(ValueError):
            model.fit(np.empty((0, 13)), np.array([]))


if __name__ == "__main__":
    unittest.main()