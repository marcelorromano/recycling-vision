# ♻️ Recycling Vision

End-to-end computer-vision pipeline that detects and classifies recyclable waste
(**paper · plastic · glass · metal**) in real time on a sorting conveyor belt —
trained with PyTorch Lightning, exported to ONNX, and served serverlessly on AWS
behind a CI/CD pipeline that redeploys on every model release.

**Live demo:** https://d2i9pfwqswdd63.cloudfront.net/

**Model history (DagsHub):** https://dagshub.com/marcelorromano/recycling-vision.mlflow/#/experiments

## Motivation

Waste sorting is still largely manual: someone watches a conveyor belt and
separates recyclables by material. Recycling Vision automates this with a YOLOv8
detector that locates and classifies each object as **paper, plastic, glass or
metal** in ~25 ms per frame (CPU), so a camera over the belt can drive robotic or
pneumatic sorting in real time.

## Results

| Metric | Value |
|---|---|
| mAP50-95 (val) | **0.722** |
| Classes | 4 — paper, plastic, glass, metal |
| Training data | 12.9k annotated objects (YOLO format) |
| Model | YOLOv8n, trained with PyTorch Lightning |
| Exported artifact | `models/most_recent.onnx` (~12 MB) |
| Latency (ONNX Runtime, CPU, 640×640) | ~25 ms |

## Architecture

### Training — model-agnostic, Lightning-first

The training loop is built on **PyTorch Lightning** and is **backbone-agnostic**:
any detector that implements `forward`, `compute_loss`, `extract_predictions`,
`export_onnx` and `save` plugs into `DetectorModule` unchanged. Today the repo
ships **YOLOv8**; in the future a **Vision Transformer** could be added, and it
is only a matter of implementing that same interface — no changes to the data 
pipeline, trainer or deploy stack.

- **Hydra** for typed, composable config (`src/training/conf/`).
- **DagsHub + MLflow + TensorBoard** for experiment tracking.
- Checkpoint → `scripts/export_model.py` → ONNX with embedded model metadata.

### Serving — serverless on AWS

```
                       ┌──────────────────────────── AWS ────────────────────────────┐
  Browser              │                                                             │
  ┌──────────────┐     │   CloudFront (HTTPS)        S3 (private bucket, OAC)        │
  │ static site  │────▶│   dXXXX.cloudfront.net ───▶ index.html · app.js · styles.css│
  │ HTML/JS/CSS  │     │                                                             │
  └──────┬───────┘     │   API Gateway (HTTP API)                                    │
         │             │   POST /detect · GET /health                               │
         └────────────▶│   CORS · throttling 20 rps · burst 40                       │
                       │            │                                                │
                       │            ▼                                                │
                       │   Lambda  (proxy, 256 MB, no credentials in the front-end)  │
                       │   IAM role: sagemaker:InvokeEndpoint on ONE endpoint only   │
                       │            │                                                │
                       │            ▼                                                │
                       │   SageMaker Serverless endpoint (2 GB, max concurrency 2)   │
                       │   Docker image → /usr/local/bin/serve → FastAPI             │
                       │   ONNX Runtime, model.tar.gz mounted at /opt/ml/model       │
                       └─────────────────────────────────────────────────────────────┘
```

The front-end holds **zero AWS credentials**: the browser posts to API Gateway, a
Lambda assumes a scoped IAM role (one endpoint only), and SageMaker Serverless runs
the ONNX model inside a Docker container.

### CI/CD — GitHub Actions + OIDC

Pushing `models/most_recent.onnx` triggers a GitHub Actions workflow that first
**validates** the ONNX graph (`scripts/validate_model.py`) and then **deploys** it
to SageMaker (`deploy/sagemaker/deploy.py`). GitHub assumes the AWS role via
**OIDC** (no long-lived AWS keys stored in GitHub).

## Model versioning

The deployed model's version is embedded in the ONNX metadata (`model_version`) and
shown in the web app footer.

| Version | Date | Model | Classes | mAP50-95 | Notes |
|---|---|---|---|---|---|
| `1.0` | 2026-09-02 | YOLOv8n | 4 | 0.722 | Initial release |

To release a new version: bump `MODEL_VERSION` in `scripts/export_model.py`,
re-export, and commit the new `models/most_recent.onnx` — the CI/CD pipeline picks
it up automatically.

## Repository layout

```
src/training/            Hydra + Lightning training pipeline (data, module, YOLOv8)
  conf/                  config.yaml, data/waste.yaml, module/, model/, training/
serve/                   inference.py (ONNX core) + app_local.py (FastAPI, local)
streamlit_app/           local Streamlit UI
deploy/sagemaker/        Serverless endpoint: container/, deploy.py, teardown.py
deploy/edge/             Public edge: lambda/handler.py, site/, deploy_edge.py, teardown_edge.py
scripts/                 export_model.py, validate_model.py, validate_container.py
.github/workflows/       CI/CD (OIDC → validate → deploy)
models/most_recent.onnx  deployed artifact (tracked on purpose: it triggers the CI)
```

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker (only for the SageMaker container validation and deploy)

### Install

```bash
uv sync   # creates .venv and installs everything (torch from the CUDA 12.6 index)
```

### Run locally (ONNX Runtime, no AWS needed)

```bash
# terminal 1 — inference API
uvicorn app_local:app --reload --port 8000 --app-dir serve

# terminal 2 — UI
streamlit run streamlit_app/app.py
```

### Train

```bash
python src/training/train.py experiment_name=<name> data.data_dir=<path/to/dataset>
```

`data.data_dir` must be overridden (the default in `src/training/conf/data/waste.yaml`
is a local path). Logs go to TensorBoard and MLflow (DagsHub); the checkpoint that
maximizes `val_map` (mAP50-95) is saved under `logs/`.

### Export to ONNX

```bash
python scripts/export_model.py <path/to/checkpoint.ckpt>
```

Writes `models/most_recent.onnx` and embeds `model_version` + class names in the metadata.

### Validate

```bash
python scripts/validate_model.py models/most_recent.onnx
python scripts/validate_container.py --image-path path/to/image.jpg   # or --skip-build
```

### Set up AWS (one-time, for deployment)

1. **Authenticate the AWS CLI:**
   ```bash
   aws sso login --profile <profile>   # or: aws configure
   ```

2. **Create the S3 bucket** that will hold the model artifact:
   ```bash
   aws s3 mb s3://<bucket> --profile <profile>
   ```

3. **Create the IAM role** (`sagemaker-recycling-role`) with:
   - a **trust policy** that allows both SageMaker and GitHub OIDC:
     ```json
     {
       "Version": "2012-10-17",
       "Statement": [
         {
           "Effect": "Allow",
           "Principal": { "Service": "sagemaker.amazonaws.com" },
           "Action": "sts:AssumeRole"
         },
         {
           "Effect": "Allow",
           "Principal": {
             "Federated": "arn:aws:iam::<ACCOUNT_ID>:oidc-provider/token.actions.githubusercontent.com"
           },
           "Action": "sts:AssumeRoleWithWebIdentity",
           "Condition": {
             "StringEquals": {
               "token.actions.githubusercontent.com:aud": "sts.amazonaws.com"
             },
             "StringLike": {
               "token.actions.githubusercontent.com:sub": "repo:<OWNER>/<REPO>:*"
             }
           }
         }
       ]
     }
     ```
   - **permissions** to deploy and serve: attach `AmazonS3FullAccess`,
     `AmazonEC2ContainerRegistryFullAccess` and `AmazonSageMakerFullAccess`, plus an
     inline policy allowing `iam:PassRole` on the role itself.

4. **Create the GitHub OIDC identity provider** (IAM → Identity providers): URL
   `https://token.actions.githubusercontent.com`, audience `sts.amazonaws.com`, and
   the thumbprint (use the Console **Get thumbprint** button).

5. **Add GitHub secrets/variables** (Settings → Secrets and variables → Actions):
   - Secret `SAGEMAKER_ROLE_ARN` = the role ARN.
   - Variables `AWS_REGION` and `AWS_S3_BUCKET`.

> **Note:** GitHub appends internal IDs to the OIDC `sub` claim (e.g.
> `repo:owner@1234/repo@5678:...`). If `repo:<OWNER>/<REPO>:*` doesn't match, print
> the actual `sub` claim from the workflow log and use the exact prefix.

### Deploy

```bash
# 1) model to SageMaker Serverless
python deploy/sagemaker/deploy.py --s3-bucket <bucket> --role-arn <role> --profile <profile>

# 2) public edge (API Gateway + Lambda + CloudFront)
python deploy/edge/deploy_edge.py --profile <profile>
```

Teardown (Serverless has no idle cost, but this keeps the account tidy):

```bash
python deploy/edge/teardown_edge.py --profile <profile>
python deploy/sagemaker/teardown.py --profile <profile>
```


