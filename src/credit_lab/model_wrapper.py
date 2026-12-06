import mlflow.pyfunc


class SklearnModelWrapper(mlflow.pyfunc.PythonModel):
    """Make predict() return the probability of default instead of a 0/1 label.

    RandomForestClassifier.predict gives 0 or 1, but AUC and the downstream
    decision (approve, review, decline) need the probability from predict_proba.
    """

    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input, params=None):
        return self.model.predict_proba(model_input)[:, 1]
