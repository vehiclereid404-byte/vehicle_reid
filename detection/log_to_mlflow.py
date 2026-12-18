"""Sends a finished run to MLflow: its settings, the numbers of every epoch, and the final grades.
Where it goes is set by the MLFLOW_TRACKING_URI environment variable (for example DagsHub)."""
import json

import truststore
truststore.inject_into_ssl()    # trust the same certificates as Windows (needed on the university network)

import mlflow
import pandas as pd
from evaluate import evaluate, evaluate_part, load_labels, on_road
from settings import RUN


def main():
    mlflow.set_experiment("detection")              # a folder that groups related runs
    with mlflow.start_run(run_name=RUN.name):       # one run = one training

        # 1. the settings of the training (left out: the folder paths of the GPU computer)
        if (RUN / "options.json").exists():          # our own detectors (detr.py) save them here
            settings = json.loads((RUN / "options.json").read_text())
        else:                                        # RF-DETR saves them in training_config.json
            config = json.loads((RUN / "training_config.json").read_text())["train_config"]
            settings = {k: v for k, v in config.items() if v is not None and k not in ("dataset_dir", "output_dir")}
        mlflow.log_params(settings)

        # 2. the numbers of every epoch: these become the charts
        history = pd.read_csv(RUN / "metrics.csv")
        for row in history.to_dict("records"):
            numbers = {k: v for k, v in row.items() if k not in ("epoch", "step") and pd.notna(v)}
            mlflow.log_metrics(numbers, step=int(row["epoch"]))

        # 3. the final grades from evaluate.py, all cars and moving cars on the road ("@" isn't allowed in names)
        for split in ["val", "train"]:
            path = RUN / "predictions" / f"{split}.csv"
            if not path.exists():                    # a run may have only val predictions
                continue
            guesses, labels = pd.read_csv(path), load_labels(split)
            grades = evaluate(guesses, labels)
            mlflow.log_metrics({f"final_{split}_{k.replace('@', '')}": v for k, v in grades.items()})
            moving = evaluate_part(guesses[on_road(guesses)], labels, (labels.state != "parked") & on_road(labels))
            mlflow.log_metrics({f"final_{split}_moving_{k.replace('@', '')}": v for k, v in moving.items()})

    print("done:", RUN.name)


if __name__ == "__main__":
    main()