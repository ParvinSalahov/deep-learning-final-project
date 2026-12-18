# Production checks

## Rebuild in a clean checkout

The December 18 check started from GitHub main at `93d4866` in a new folder on
Windows with Python 3.13, Node 22.18 and Edge. No saved model files, H&M
records or deployed service keys were needed. The steps below include the
additional tests and dependencies on this branch.

From the repository root in PowerShell, use a new environment.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-api.txt
npm ci
npm --prefix frontend ci
npm run db:local
npm run build
python -m pytest -q
```

If pytest cannot create its default Windows temporary directory, give it a new,
unused folder. Pytest clears an existing base directory, so generate a unique name.

```powershell
python -m pytest -q --basetemp ".venv/test-$([guid]::NewGuid())"
```

Build the synthetic data and wait for the fingerprint check to pass. Run each
training command from `demo` so it reads the synthetic configuration. Stop if
a command fails. These thread limits are optional on CPU.

```powershell
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$env:OPENBLAS_NUM_THREADS = '3'
python src/build_demo.py --data-only
Set-Location demo
python ../src/train.py --split rerank_train
python ../src/train.py --split validation
python ../src/train.py --split test
python ../src/train_reranker.py --epochs 20 --batch-size 512
python ../src/train_preference_encoder.py --split test
Set-Location ..
python src/export_demo.py
```

The original clean build matched the synthetic fingerprints for 1,735 products,
20,000 shoppers and 189,271 purchases. All 90 original tests passed with the
isolated temp folder. The retrained bundle loaded and passed a browser smoke
test. This checks the workflow. It does not establish bitwise equality with
the deployed weights.

## Test an outage and recovery locally

Use a disposable local secret for both processes. In the first terminal, create
`.env` from `.env.example` only if no file exists, set `MODAL_API_KEY` in that
file, then run the Worker against a loopback URL.

```powershell
npm run dev -- --port 8794 --var MODAL_URL:http://127.0.0.1:8146
```

In a second terminal run `node tests/modal-outage.mjs`. The test starts an
HTTP 503 server on port 8146 and closes it when done. It checks catalog browsing,
product details, saved favorites after refresh, the exact twelve most popular
products on For You, and an unavailable Lab with no misleading rankings.
Keep the Worker running. Activate the Python environment in the second
terminal and set `INFERENCE_API_KEY` to the same disposable local value.
Start `python -m uvicorn src.api.app:app --port 8146`. In a third terminal run
`node tests/storefront.mjs http://127.0.0.1:8794` to verify recovery. Stop both
local servers once finished. Neither test switches off the public service.

## Measure hosted latency

Sign in to the Modal workspace that hosts `fashion-recsys-api`. The benchmark
reads the runner count for `fastapi_app`. It sends shopper requests only to
the public Worker with its own visitor cookie. It never needs the inference key.

```powershell
python src/benchmark_production_latency.py --cycles 20
python src/generate_charts.py --latency-only
```

Use `--resume` only for an interrupted run with the same deployment. Completed
cycles are checkpointed under `runs/worker_latency.json`. Missing responses,
model changes, unconfirmed cold starts or missing reranker timings stop the
run. Previous published results stay in place until the new run completes.

Each cycle waits for zero containers, running inputs and queued inputs, sends
one Classic neutrals recommendation, then verifies one container. These checks
bracket the request and exclude the polling time. Other visitors can extend
the wait. The service is never stopped or reconfigured. The cold sample includes
client connection setup when the previous connection has expired.

Each cycle then times two warm rounds of Classic neutrals, Just browsing and
Guest. The benchmark uses concurrency one. Timings include the Worker, D1
and Modal. Initial session creation is excluded. Two additional history
comparisons per cycle give paired model timings over the same 200 candidates.
Subtracting each pair isolates the timed call to the neural reranker. This
excludes the preceding category affinity and popularity lookups. It does
not measure the latency difference between two separate HTTP routes. The API computes both rankings before selecting a response.

Report sample counts with each p95. Percentiles use linear interpolation
between sorted observations. Even 20 cold starts give a rough tail estimate.

## December 18 observations

The Worker returned synthetic-v2 throughout. The median cold round trip was
9.16 s and p95 was 12.64 s over 20 confirmed starts. Warm p95 ranged from
732 ms for guests to 911 ms for preferences. One warm-group preference
request took 10.34 s and remains in the sample. The benchmark does not
independently verify runner state on each warm request, so the cause of
that delay is unknown. The paired reranking stage added 0.33 ms on average
and 0.45 ms at p95 across 40 comparisons.

All 95 Python tests passed after adding the benchmark checks. During a
simulated HTTP 503 outage the local storefront retained saved favorites,
showed the twelve most popular products on For You and displayed a Lab
error without rankings. Normal browsing and ranking passed after recovery.
