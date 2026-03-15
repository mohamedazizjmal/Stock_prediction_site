import pytest
import numpy as np
import pandas as pd


def _make_sample_df(n=200):
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    np.random.seed(42)
    close = 150 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame(
        {
            "Open": close - np.random.rand(n),
            "High": close + np.abs(np.random.randn(n)),
            "Low": close - np.abs(np.random.randn(n)),
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, n),
        },
        index=dates,
    )


class TestLinearRegression:
    def test_train_and_predict(self):
        from src.feature_engineering import create_features, prepare_train_test
        from src.models.linear_regression import LinearRegressionModel

        df = create_features(_make_sample_df())
        X_train, X_test, y_train, y_test, cols = prepare_train_test(df)

        model = LinearRegressionModel()
        model.train(X_train, y_train)
        preds = model.predict(X_test)

        assert len(preds) == len(X_test)
        assert model.is_trained

    def test_coefficients(self):
        from src.feature_engineering import create_features, prepare_train_test
        from src.models.linear_regression import LinearRegressionModel

        df = create_features(_make_sample_df())
        X_train, X_test, y_train, y_test, cols = prepare_train_test(df)

        model = LinearRegressionModel()
        model.train(X_train, y_train)
        coefs = model.get_coefficients(cols)

        assert "intercept" in coefs
        assert len(coefs) == len(cols) + 1


class TestXGBoost:
    @pytest.mark.parametrize("preset", ["Fast", "Balanced", "Always Accurate"])
    def test_train_and_predict(self, preset):
        pytest.importorskip("xgboost")

        from src.feature_engineering import create_features, prepare_train_test
        from src.models.xgboost_model import XGBoostModel

        df = create_features(_make_sample_df())
        X_train, X_test, y_train, y_test, cols = prepare_train_test(df)

        model = XGBoostModel(preset=preset)
        model.train(X_train, y_train)
        preds = model.predict(X_test)

        assert len(preds) == len(X_test)
        assert model.is_trained

    def test_feature_importance(self):
        pytest.importorskip("xgboost")

        from src.feature_engineering import create_features, prepare_train_test
        from src.models.xgboost_model import XGBoostModel

        df = create_features(_make_sample_df())
        X_train, X_test, y_train, y_test, cols = prepare_train_test(df)

        model = XGBoostModel()
        model.train(X_train, y_train)
        imps = model.get_feature_importance(cols)

        assert len(imps) == len(cols)
        assert all(v >= 0 for v in imps.values())


class TestEvaluation:
    def test_calculate_metrics(self):
        from src.evaluation import calculate_metrics

        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 390, 510])
        metrics = calculate_metrics(y_true, y_pred)

        assert "MAE" in metrics
        assert "RMSE" in metrics
        assert "MAPE (%)" in metrics
        assert "R²" in metrics
        assert metrics["MAE"] == pytest.approx(10.0)
        assert metrics["R²"] > 0.99
