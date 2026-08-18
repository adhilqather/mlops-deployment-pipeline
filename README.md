# MLOps Deployment Pipeline for Computer Vision

End-to-end MLOps pipeline for training, validating, deploying, and monitoring computer vision models at scale.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-24%2B-2496ed?logo=docker&logoColor=white)](https://docker.com)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-1.28%2B-326ce5?logo=kubernetes&logoColor=white)](https://kubernetes.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.8%2B-0194e2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Data      │────▶│  Training   │────▶│  Registry   │────▶│ Deployment  │
│  Ingestion  │     │  Pipeline   │     │  & Version  │     │  & Serving  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                    │                    │
                           ▼                    ▼                    ▼
                    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
                    │ Experiment  │     │  Model      │     │ Monitoring  │
                    │  Tracking   │     │ Validation  │     │  & Alerting │
                    │  (MLflow)   │     │  (Tests)    │     │ (Prometheus)│
                    └─────────────┘     └─────────────┘     └─────────────┘
```

## Features

- **Data Pipeline**: DVC versioning, data validation (Great Expectations), feature store (Feast)
- **Training**: Distributed (PyTorch DDP/FSDP), hyperparameter tuning (Optuna/Ray Tune), reproducibility
- **Model Registry**: MLflow with staging (Staging/Production), lineage tracking, model cards
- **Validation**: Automated testing (accuracy, latency, fairness, robustness, drift detection)
- **Deployment**: Kubernetes (KServe/Knative), Triton Inference Server, canary/blue-green
- **Monitoring**: Prometheus + Grafana, Evidently AI drift detection, latency/throughput SLAs
- **CI/CD**: GitHub Actions / Argo Workflows, automated rollback on metric regression

## Quick Start

```bash
# Setup local development
make setup-dev

# Run full pipeline locally (Docker Compose)
docker-compose up -d

# Train model
dvc repro train

# Register model
mlflow models register -m runs:/<run_id>/model -n yolov8-detection

# Deploy to Kubernetes
kubectl apply -k deploy/overlays/production
```

## Project Structure

```
mlops-cv-pipeline/
├── data/
│   ├── ingestion/           # Data download, validation, preprocessing
│   ├── validation/          # Great Expectations suites
│   └── feature_store/       # Feast feature definitions
├── training/
│   ├── pipelines/           # Training pipeline definitions (Kubeflow/Argo)
│   ├── configs/             # Model configs (YAML)
│   ├── hpo/                 # Hyperparameter optimization
│   └── distributed/         # DDP/FSDP/DeepSpeed configs
├── registry/
│   ├── model_cards/         # Model documentation templates
│   ├── validation/          # Model validation suites
│   └── promotion/           # Staging → Production promotion rules
├── deployment/
│   ├── kserve/              # KServe InferenceService configs
│   ├── triton/              # Triton model repository
│   ├── docker/              # Multi-stage Dockerfiles
│   └── helm/                # Helm charts for K8s deployment
├── monitoring/
│   ├── prometheus/          # Prometheus rules & alerts
│   ├── grafana/             # Dashboards (JSON)
│   ├── evidently/           # Drift detection configs
│   └── slack/               # Alert notifications
├── ci-cd/
│   ├── github-actions/      # CI/CD workflows
│   ├── argo/                # Argo Workflows
│   └── scripts/             # Deployment scripts
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/            # Model contract tests
│   └── performance/         # Latency/throughput benchmarks
└── Makefile
```

## Supported Model Formats & Serving

| Format | Triton | TorchServe | KServe | ONNX Runtime | TensorRT-LLM |
|--------|--------|------------|--------|--------------|--------------|
| PyTorch | ✅ | ✅ | ✅ | ✅ | ❌ |
| ONNX | ✅ | ✅ | ✅ | ✅ | ❌ |
| TensorRT | ✅ | ❌ | ✅ | ❌ | ❌ |
| TensorFlow | ✅ | ❌ | ✅ | ✅ | ❌ |
| TFLite | ✅ | ❌ | ❌ | ❌ | ❌ |
| CoreML | ❌ | ❌ | ❌ | ❌ | ❌ |

## Model Validation Suite

```python
# Automated validation on promotion
from validation.suite import ModelValidator

validator = ModelValidator(
    model_uri="models:/yolov8-detection/Production",
    test_data="s3://bucket/test-data/",
    thresholds={
        "map50": 0.45,
        "latency_p99_ms": 50,
        "drift_score": 0.1,
        "fairness_dp": 0.1
    }
)

results = validator.run_all()
validator.assert_passed(results)
```

## Monitoring Dashboard

Key metrics tracked:

- **Model Performance**: mAP, precision, recall, F1 per class
- **Serving Latency**: p50, p95, p99, throughput (req/s)
- **Data Drift**: Feature distribution (KS test), prediction drift (PSI)
- **Concept Drift**: Label distribution shift, performance decay
- **System Health**: GPU utilization, memory, queue depth, error rate

## CI/CD Pipeline

```yaml
# .github/workflows/ml-pipeline.yml
stages:
  - lint:        ruff, mypy, black, hadolint
  - test:        pytest (unit + integration), coverage >85%
  - train:       DVC pipeline (smoke test: 1 epoch)
  - validate:    Model validation suite
  - build:       Multi-arch Docker images → GHCR
  - deploy:      Canary → Production (Argo Rollouts)
  - monitor:     Post-deploy health checks
```

## Quick Commands

```bash
# Data versioning
dvc add data/raw/
dvc push

# Experiment tracking
mlflow ui --port 5000

# Hyperparameter tuning
python training/hpo/optimize.py --trials 100

# Model validation
pytest tests/validation/ -v

# Deploy canary
kubectl argo rollouts set image rollout/yolov8 yolov8=ghcr.io/user/yolov8:v1.2.3

# Check drift
python monitoring/evidently/check_drift.py --reference data/train --current data/prod
```

## Performance Targets

| Metric | Target | Alert Threshold |
|--------|--------|-----------------|
| End-to-end Latency (p99) | < 100ms | > 200ms |
| Throughput | > 100 req/s | < 50 req/s |
| Model mAP@50 | > 0.50 | < 0.45 |
| Data Drift (PSI) | < 0.1 | > 0.2 |
| GPU Utilization | 70-85% | < 40% or > 95% |
| Error Rate | < 0.1% | > 1% |

## Citation

```bibtex
@misc{mlops-cv-pipeline,
  author = {Adhil Qather},
  title = {MLOps Deployment Pipeline for Computer Vision},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/adhilqather/mlops-cv-pipeline}}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.
