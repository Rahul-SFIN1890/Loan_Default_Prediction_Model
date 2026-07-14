from fastapi import FastAPI, UploadFile, File, Request
import pandas as pd
import time

from app.predict import predict_dataframe
from src.logger import logger

app = FastAPI(
    title="Loan Default Prediction API"
)

logger.info("Loan Default Prediction API Started")


@app.get("/")
def home():

    logger.info("Home endpoint accessed")

    return {
        "message": "Loan Default Prediction API Running"
    }


@app.post("/batch_predict")
async def batch_predict(
    request: Request,
    file: UploadFile = File(...)
):

    start_time = time.time()

    request_id = request.headers.get(
        "X-Request-ID",
        "UNKNOWN"
    )

    try:

        logger.info(f"[{request_id}] Prediction request received")

        logger.info(
            f"[{request_id}] Uploaded file: {file.filename}"
        )

        df = pd.read_csv(file.file)

        logger.info(
            f"[{request_id}] Dataset loaded successfully."
        )

        logger.info(
            f"[{request_id}] Dataset Shape: {df.shape}"
        )

        logger.info(
            f"[{request_id}] Number of Features: {len(df.columns)}"
        )

        logger.info(
            f"[{request_id}] Starting prediction..."
        )

        result = predict_dataframe(
            df,
            request_id
        )

        execution_time = round(
            time.time() - start_time,
            2
        )

        logger.info(
            f"[{request_id}] Model Inference Time: {execution_time} sec"
        )

        return result.to_dict(
            orient="records"
        )

    except Exception as e:

        logger.exception(
            f"[{request_id}] Prediction failed: {str(e)}"
        )

        raise