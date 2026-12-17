import modal

app = modal.App("fashion-recsys-api")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn>=0.30.0",
        "numpy>=1.26.0",
        "faiss-cpu>=1.8.0",
        "pydantic>=2.0.0",
    )
    .add_local_dir("src/api", remote_path="/root/src/api")
    .add_local_dir("bundle/synthetic", remote_path="/root/bundle/synthetic")
)

@app.function(
    image=image,
    cpu=2.0,
    memory=2048,
    secrets=[modal.Secret.from_name("recsys-api-secret")],
    scaledown_window=300,
)
@modal.asgi_app()
def fastapi_app():
    import os
    os.environ["MODEL_BUNDLE_DIR"] = "/root/bundle/synthetic"
    from src.api.app import app as api
    return api