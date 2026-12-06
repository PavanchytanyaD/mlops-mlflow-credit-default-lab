# Serves the champion model exported by `python -m credit_lab.export_model`.
FROM python:3.12-slim

WORKDIR /app

# install exactly what MLflow recorded when the model was logged
COPY serving/model/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY serving/model /app/model

EXPOSE 5001
CMD ["mlflow", "models", "serve", "-m", "/app/model", "--env-manager", "local", "-h", "0.0.0.0", "-p", "5001"]
