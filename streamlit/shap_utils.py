import shap
import joblib
import pandas as pd
import re

model = joblib.load(
    "models/final_loan_default_model_lgbm.pkl"
)

explainer = joblib.load(
    "models/lgbm_shap_explainer.pkl"
)

def explain_customer(customer_row):

    customer_row = customer_row.copy()

    customer_row.columns = [
        re.sub(
            r'[^A-Za-z0-9_]',
            '_',
            col
        )
        for col in customer_row.columns
    ]

    shap_values = explainer.shap_values(
        customer_row
    )

    if isinstance(
        shap_values,
        list
    ):
        shap_values = shap_values[1]

    explanation = pd.DataFrame({
        "Feature":
        customer_row.columns,

        "Impact":
        shap_values[0]
    })

    explanation[
        "Abs_Impact"
    ] = (
        explanation[
            "Impact"
        ].abs()
    )

    explanation = (
        explanation
        .sort_values(
            "Abs_Impact",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    return explanation