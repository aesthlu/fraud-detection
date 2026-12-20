import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fraud_detection.schema import SECONDS_PER_DAY


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Construit les features à partir des colonnes brutes du dataset.

    C'est un transformer scikit-learn : il fait partie du pipeline enregistré
    dans MLflow, donc l'inférence applique exactement les mêmes transformations
    que l'entraînement (pas de risque de « training/serving skew »).
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # `hour` (0-23) : les fraudes sont plus fréquentes la nuit.
        # `Amount_log` : les montants sont très asymétriques.
        # `Time` brut (secondes depuis le début du dataset) ne généralise pas au futur.
        return X.assign(
            hour=(X["Time"] % SECONDS_PER_DAY) // 3600,
            Amount_log=np.log1p(X["Amount"]),
        ).drop(columns=["Time", "Amount"])
