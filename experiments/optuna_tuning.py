"""Illustrative Optuna search. Use validation only; keep test data untouched."""
import argparse
import optuna
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()

    def objective(trial):
        params = {
            "lr0": trial.suggest_float("lr0", 1e-4, 1e-2, log=True),
            "momentum": trial.suggest_float("momentum", 0.80, 0.98),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "batch": trial.suggest_categorical("batch", [8, 16]),
        }
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, **params,
                    project="runs/optuna", name=f"trial_{trial.number}", exist_ok=True)
        val = model.val(data=a.data, split="val", imgsz=a.imgsz)
        return float(val.box.map)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=a.trials)
    print("Best mAP50-95:", study.best_value)
    print("Best parameters:", study.best_params)

if __name__ == "__main__":
    main()
