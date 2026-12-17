import modal

app = modal.App("fashion-recsys-api")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements-api.txt")
    .add_local_dir("src", remote_path="/root/src", ignore=["**/__pycache__/**"])
    .add_local_dir("bundle/synthetic-v2", remote_path="/root/bundle/synthetic-v2")
)

@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    secrets=[modal.Secret.from_name("recsys-api-secret")],
    scaledown_window=60,
    max_containers=1,
)
@modal.asgi_app()
def fastapi_app():
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MODEL_BUNDLE_DIR"] = "/root/bundle/synthetic-v2"
    from src.api.app import app as api
    return api
