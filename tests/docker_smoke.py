"""Run in the inference container with the exported synthetic bundle mounted."""
import os

from fastapi.testclient import TestClient

from src.api.app import app


def main():
    headers = {"x-api-key": os.environ["INFERENCE_API_KEY"]}
    with TestClient(app) as client:
        ready = client.get("/ready").json()
        print(ready)
        assert ready == {"ready": True, "catalog_size": 1735}
        assert client.post("/recommend", json={}).status_code == 401
        history = []
        for profile in ({}, {"history_ids": history}, {"styles": ["Classic"]}):
            response = client.post("/recommend", headers=headers, json=profile)
            response.raise_for_status()
            result = response.json()
            ids = result["product_ids"]
            assert len(set(ids)) == len(ids) == 12
            assert all(str(item) in app.state.model.article_to_idx for item in ids)
            if not profile:
                history.extend(ids[:3])
            print(result["model_version"], result["method"], len(ids))


if __name__ == "__main__":
    main()
