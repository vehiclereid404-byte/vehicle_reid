"""Sends a finished run to MLflow: its settings, the numbers of every epoch, and the final grades.
Where it goes is set by the MLFLOW_TRACKING_URI environment variable (for example DagsHub)."""
import json

import truststore
truststore.inject_into_ssl()    # trust the same certificates as Windows (needed on the university network)

import mlflow
import pandas as pd
from evaluate import evaluate, load_labels
from settings import RUN


def main():
    mlflow.set_experiment("detection")              # a folder that groups related runs
    with mlflow.start_run(run_name=RUN.name):       # one run = one training

        # 1. the settings of the training (left out: the folder paths of the GPU computer)
        config = json.loads((RUN / "training_config.json").read_text())["train_config"]
        settings = {k: v for k, v in config.items() if v is not None and k not in ("dataset_dir", "output_dir")}
        mlflow.log_params(settings)

        # 2. the numbers of every epoch: these become the charts
        history = pd.read_csv(RUN / "metrics.csv")
        for row in history.to_dict("records"):
            numbers = {k: v for k, v in row.items() if k not in ("epoch", "step") and pd.notna(v)}
            mlflow.log_metrics(numbers, step=int(row["epoch"]))

        # 3. the final grades from evaluate.py ("@" isn't allowed in MLflow names)
        for split in ["val", "train"]:
            grades = evaluate(pd.read_csv(RUN / "predictions" / f"{split}.csv"), load_labels(split))
            mlflow.log_metrics({f"final_{split}_{k.replace('@', '')}": v for k, v in grades.items()})

    print("done:", RUN.name)


if __name__ == "__main__":
    main()