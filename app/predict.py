import joblib
import pandas as pd
import re

from src.logger import logger

logger.info("Loading trained LightGBM model...")

try:

    model = joblib.load(
        "models/final_loan_default_model_lgbm.pkl"
    )

    feature_names = joblib.load(
        "models/lgbm_feature_names.pkl"
    )

    logger.info(
        "Model and feature names loaded successfully."
    )

except Exception as e:

    logger.exception(
        f"Failed to load model: {e}"
    )

    raise


def predict_dataframe(
    df,
    request_id
):

    try:

        logger.info(
            f"[{request_id}] Prediction pipeline started."
        )

        logger.info(
            f"[{request_id}] Original Dataset Shape: {df.shape}"
        )

        df.columns = [
            re.sub(
                r'[^A-Za-z0-9_]',
                '_',
                col
            )
            for col in df.columns
        ]

        logger.info(
            f"[{request_id}] Column names standardized."
        )

        df = df[feature_names]

        logger.info(
            f"[{request_id}] Feature selection completed. Features used: {len(feature_names)}"
        )

        logger.info(
            f"[{request_id}] Running model prediction..."
        )

        predictions = model.predict(df)

        logger.info(
            f"[{request_id}] Calculating prediction probabilities..."
        )

        probabilities = model.predict_proba(df)[:, 1]

        logger.info(
            f"[{request_id}] Preparing output dataframe..."
        )

        result = pd.DataFrame()

        result["prediction"] = predictions

        result["default_probability"] = probabilities

        result["risk_level"] = result[
            "default_probability"
        ].apply(
            lambda x:
            "High Risk"
            if x >= 0.70
            else (
                "Medium Risk"
                if x >= 0.40
                else "Low Risk"
            )
        )

        logger.info(
            f"[{request_id}] Prediction completed successfully for {len(result)} records."
        )

        return result

    except Exception as e:

        logger.exception(
            f"[{request_id}] Prediction pipeline failed: {e}"
        )

        raise