import numpy as np
from fastapi.testclient import TestClient

import app as web


class Fake:
    def forecast(self, horizon, inputs):
        return np.ones((1, horizon)), np.ones((1, horizon, 10))


def test_api(monkeypatch):
    monkeypatch.setattr(web, "load_model", Fake)
    with TestClient(web.app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/").status_code == 200
        r = c.post("/api/forecast", json={"values": list(range(10)), "horizon": 5})
        assert r.status_code == 200 and len(r.json()["forecast"]) == 5
        assert c.post("/api/forecast", json={"values": [1], "horizon": 5}).status_code == 422
        big = c.post("/api/forecast", content=b"x" * (web.MAX_BODY + 1))
        assert big.status_code == 413
