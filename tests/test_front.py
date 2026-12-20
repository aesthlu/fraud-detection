"""Tests du front Streamlit, sans API réelle : les appels HTTP sont remplacés par une fausse API.

AppTest exécute les pages Streamlit sans navigateur, dans ce processus : on peut donc
remplacer `requests.request` comme dans n'importe quel test.
"""

import io
from pathlib import Path

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from fraud_detection.front import api_client
from fraud_detection.front.api_client import ApiError, load_examples
from fraud_detection.schema import FEATURES

APP = str(Path(api_client.__file__).with_name("app.py"))  # chemin absolu
HEALTH = {
    "status": "ok",
    "model_name": "fraud-detection",
    "model_version": 3,
    "run_id": "abc",
    "threshold": 0.015,
    "metrics": {"test_recall": 0.81, "test_precision": 0.29},
}


class FakeResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code, self._body = status_code, body
        self.ok = status_code < 400
        self.text = str(body)

    def json(self) -> dict:
        return self._body


def score(t: dict) -> dict:
    """Fausse règle de décision : un gros montant est suspect."""
    p = 0.9 if t["Amount"] > 100 else 0.001
    return {"fraud_probability": p, "is_fraud": p >= 0.015, "threshold": 0.015, "model_version": "3"}


@pytest.fixture
def fake_api(monkeypatch):
    """Remplace l'API : enregistre les appels et répond comme la vraie."""
    calls: list[tuple[str, dict | None]] = []

    def fake_request(method, url, timeout, json=None):
        path = url.removeprefix(api_client.API_URL)
        calls.append((path, json))
        if path == "/health":
            return FakeResponse(200, HEALTH)
        if path == "/predict":
            return FakeResponse(200, score(json))
        if path == "/predict/batch":
            return FakeResponse(200, {"predictions": [score(t) for t in json["transactions"]]})
        return FakeResponse(404, {"detail": "Not Found"})

    monkeypatch.setattr(api_client.requests, "request", fake_request)
    st.cache_data.clear()  # l'état de l'API est mis en cache entre deux exécutions
    return calls


@pytest.fixture
def api_down(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(api_client.requests, "request", refuse)
    st.cache_data.clear()


def transactions(amounts: list[float]) -> pd.DataFrame:
    rows = [{**dict.fromkeys(FEATURES, 0.0), "Amount": a} for a in amounts]
    return pd.DataFrame(rows)


# --- client HTTP ------------------------------------------------------------


def test_unreachable_api_gives_a_readable_error(api_down):
    with pytest.raises(ApiError, match="ne répond pas"):
        api_client.get_health()


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (422, {"detail": [{"loc": ["body", "Amount"]}, {"loc": ["body", "V3"]}]}, "Amount, V3"),
        (503, {"detail": "Modèle non chargé"}, "pas chargé"),
        (500, {"detail": "boom"}, "500"),
    ],
)
def test_api_errors_are_translated(monkeypatch, status, body, message):
    monkeypatch.setattr(api_client.requests, "request", lambda *a, **k: FakeResponse(status, body))

    with pytest.raises(ApiError, match=message):
        api_client.predict(dict.fromkeys(FEATURES, 0.0))


def test_batch_is_split_into_chunks_and_keeps_row_order(fake_api):
    df = transactions([500.0] + [1.0] * 2499)

    result = api_client.predict_batch(df)

    assert [len(body["transactions"]) for _, body in fake_api] == [1000, 1000, 500]
    assert len(result) == 2500 and result.index.equals(df.index)
    assert result["is_fraud"].tolist()[:2] == [True, False]


def test_examples_are_valid_transactions():
    examples = load_examples()

    assert {e["is_fraud"] for e in examples} == {True, False}
    assert all(list(e["transaction"]) == FEATURES for e in examples)


# --- pages ------------------------------------------------------------------


def test_home_shows_the_model_in_service(fake_api):
    at = AppTest.from_file(APP).run()

    assert not at.exception
    assert "API connectée · modèle v3" in [s.value for s in at.sidebar.success]
    assert {m.label: m.value for m in at.metric}["Fraudes détectées"] == "81 %"


def test_home_warns_when_api_is_down(api_down):
    at = AppTest.from_file(APP).run()

    assert not at.exception
    assert "API injoignable" in [e.value for e in at.sidebar.error]
    assert any("ne répond pas" in w.value for w in at.warning)


def test_transaction_page_shows_verdict_and_compares_with_reality(fake_api):
    at = AppTest.from_file(APP).run()
    at.switch_page("views/transaction.py").run()
    fraud = next(e for e in load_examples() if e["is_fraud"] and e["transaction"]["Amount"] > 100)

    at.selectbox(key="example").select(fraud["label"]).run()
    at.button(key="FormSubmitter:transaction-Analyser").click().run()

    assert not at.exception
    assert any("Fraude suspectée" in e.value for e in at.error)
    assert any("a vu juste" in i.value for i in at.info)
    assert fake_api[-1][1]["Amount"] == fraud["transaction"]["Amount"]
    assert len(at.session_state["history"]) == 1


def test_transaction_page_blocks_when_api_is_down(api_down):
    at = AppTest.from_file(APP).run()
    at.switch_page("views/transaction.py").run()

    assert not at.exception
    assert any("ne répond pas" in e.value for e in at.error)
    assert [b.label for b in at.button] == ["Revérifier la connexion"]  # pas de formulaire


def csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def test_file_page_scores_and_compares_with_class(fake_api):
    df = transactions([500.0, 1.0, 2.0, 300.0]).assign(Class=[1, 0, 1, 0])
    at = AppTest.from_file(APP).run()
    at.switch_page("views/lot.py").run()

    at.file_uploader[0].upload("tx.csv", csv_bytes(df), "text/csv").run()

    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Alertes"] == "2"
    assert metrics["Fraudes détectées"] == "1 / 2"
    assert metrics["Fausses alertes"] == "1"


def test_file_page_rejects_missing_columns(fake_api):
    df = transactions([1.0]).drop(columns=["V7", "Amount"])
    at = AppTest.from_file(APP).run()
    at.switch_page("views/lot.py").run()

    at.file_uploader[0].upload("tx.csv", csv_bytes(df), "text/csv").run()

    assert any("Colonnes manquantes : V7, Amount" in e.value for e in at.error)
    assert [path for path, _ in fake_api if path == "/predict/batch"] == []
