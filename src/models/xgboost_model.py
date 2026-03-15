import numpy as np


class XGBoostModel:
    """XGBoost regressor for next-day stock close prediction."""

    def __init__(self, preset: str = "Balanced"):
        from xgboost import XGBRegressor

        self.preset = preset
        params = self._preset_params(preset)

        self.model = XGBRegressor(
            **params,
            random_state=42,
            objective="reg:squarederror",
        )
        self.is_trained = False

    @staticmethod
    def _preset_params(preset: str) -> dict:
        if preset == "Fast":
            return {
                "n_estimators": 180,
                "max_depth": 3,
                "learning_rate": 0.07,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            }
        if preset in ["Accurate", "Always Accurate"]:
            return {
                "n_estimators": 800,
                "max_depth": 5,
                "learning_rate": 0.015,
                "subsample": 0.92,
                "colsample_bytree": 0.92,
                "reg_alpha": 0.2,
                "reg_lambda": 1.5,
            }

        # Balanced default profile
        return {
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.03,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self, feature_names: list) -> dict:
        if not self.is_trained:
            return {}

        importances = self.model.feature_importances_
        return dict(zip(feature_names, importances))
