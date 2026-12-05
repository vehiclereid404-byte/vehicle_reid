"""Sends a finished ReID run to MLflow: the model's settings, the numbers of every epoch, and the final grades.
Where it goes is set by the MLFLOW_TRACKING_URI environment variable (for example DagsHub). For example
    python reid/log_to_mlflow.py                        the run in settings.py
    python reid/log_to_mlflow.py transreid_imagenet     another run"""
import importlib
import sys

import truststore
truststore.inject_into_ssl()    # trust the same certificates as Windows (needed on the university network)

import mlflow
import numpy as np
import pandas as pd
from evaluate import evaluate, load_photos
from settings import MODEL, ROOT, RUN


def main():
    run = ROOT / "runs" / sys.argv[1] if len(sys.argv) > 1 else RUN
    model_file = importlib.import_module(f"models.{MODEL}")
    mlflow.set_experiment("reid")                   # a folder that groups related runs
    with mlflow.start_run(run_name=run.name):

        # 1. the settings: the numbers in capital letters at the top of the model file
        mlflow.log_params({k: v for k, v in vars(model_file).items() if k.isupper() and isinstance(v, (int, float, tuple))})

        # 2. the numbers of every epoch (only a trained run has metrics.csv): these become the charts
        if (run / "metrics.csv").exists():
            for row in pd.read_csv(run / "metrics.csv").to_dict("records"):
                numbers = {k.replace(" ", "_"): v for k, v in row.items() if k != "epoch" and pd.notna(v)}
                mlflow.log_metrics(numbers, step=int(row["epoch"]))

        # 3. the final grades of every split that has fingerprints
        for split in ["val", "test"]:
            if (run / "fingerprints" / f"{split}.npy").exists():
                grades = evaluate(np.load(run / "fingerprints" / f"{split}.npy"), load_photos(split))
                mlflow.log_metrics({f"final_{split}_{k}": v for k, v in grades.items()})

    print("done:", run.name)


if __name__ == "__main__":
    main()
