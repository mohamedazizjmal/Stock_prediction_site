import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class LinearRegressionModel:
    """Linear Regression model with StandardScaler pipeline."""

    def __init__(self):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ])
        self.is_trained = False

    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True

    def predict(self, X) -> np.ndarray:
        return self.pipeline.predict(X)

    def get_coefficients(self, feature_names: list) -> dict:
        if not self.is_trained:
            return {}
        regressor = self.pipeline.named_steps["regressor"]
        coefs = dict(zip(feature_names, regressor.coef_))
        coefs["intercept"] = regressor.intercept_
        return coefs
