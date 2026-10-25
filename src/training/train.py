# training/train.py
import sys
from pathlib import Path

# Add src/ to Python path so internal imports work (e.g. training.data.taco_datamodule)
_src_path = str(Path(__file__).resolve().parent.parent)
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

import os
import hydra
import dagshub
import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, MLFlowLogger
from dotenv import load_dotenv


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Set seed
    pl.seed_everything(cfg.seed, workers=True)

    # Data
    datamodule = instantiate(cfg.data)

    # Model (raw detector, e.g. YOLOv8Model)
    raw_model = instantiate(cfg.model)

    # LightningModule wrapper
    model = instantiate(cfg.module, model=raw_model)

    # Callbacks
    callbacks = [
        instantiate(cfg.training.checkpoint),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    if cfg.training.get("early_stopping"):
        callbacks.append(instantiate(cfg.training.early_stopping))

    # Loggers
    loggers = [
        TensorBoardLogger(
            save_dir=cfg.logging.tensorboard.save_dir,
            name=cfg.logging.name,
        ),
    ]

    # MLflow
    # Uses the MLFLOW_TRACKING_URI configured by dagshub.init(mlflow=True) (remote DagsHub).
    # Falls back to local ./mlruns when the env var is not set.
    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.logging.mlflow.experiment_name,
        run_name=cfg.logging.mlflow.run_name,
        tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"),
    )
    mlflow_logger.log_hyperparams(OmegaConf.to_container(cfg))
    loggers.append(mlflow_logger)

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator=cfg.training.accelerator,
        devices=cfg.training.devices,
        precision=cfg.training.precision,
        gradient_clip_val=cfg.training.gradient_clip_val,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        callbacks=callbacks,
        logger=loggers,
        log_every_n_steps=cfg.logging.log_every_n_steps,
    )

    # Train
    trainer.fit(model, datamodule)

    # Test
    trainer.test(model, datamodule, ckpt_path="best")


if __name__ == "__main__":
    # Load .env from the project root (one level up from src/)
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)

    # Allow MLflow file store (MLflow 3.14+ blocks it by default)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    dagshub.init(
        repo_owner="marcelorromano",
        repo_name="recycling-vision",
        mlflow=True,
    )

    main()
