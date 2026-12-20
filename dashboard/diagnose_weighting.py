"""Inspect the registered prediction task and test its trainer on synthetic data."""

import inspect
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4


def source_file(obj):
    try:
        return inspect.getsourcefile(obj) or "(unknown)"
    except (TypeError, OSError):
        return "(unknown)"


def main():
    from app.celery_app import celery_app

    celery_app.loader.import_default_modules()
    task_name = "app.prediction_tasks.run_prediction_training_job"
    task = celery_app.tasks.get(task_name)
    if task is None:
        print("task_registered = False")
        return

    print("task_registered = True")
    run = inspect.unwrap(task.run)
    run = getattr(run, "__func__", run)
    print("task_file =", source_file(run))
    namespace = getattr(run, "__globals__", {})
    trainer = namespace.get("train_prediction_model")
    if not callable(trainer):
        print("trainer_found = False")
        print("The task does not expose train_prediction_model as a global.")
        return

    print("trainer_found = True")
    print("trainer_module =", getattr(trainer, "__module__", "(unknown)"))
    print("trainer_file =", source_file(trainer))
    fit = getattr(trainer, "__globals__", {}).get("_fit_prediction_model")
    print("fit_file =", source_file(fit) if callable(fit) else "(not found)")
    fit_names = getattr(getattr(fit, "__code__", None), "co_names", ())
    print("fit_calls_comparison =", "_compare_ordinal_weighting" in fit_names)

    import pandas as pd

    labels = [level for level in range(1, 6) for _ in range(20)]
    data = pd.DataFrame({"x": list(range(len(labels))), "target": labels})
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = trainer(
            data,
            target_column="target",
            feature_columns=["x"],
            categorical_columns=[],
            target_scores={level: float(level) for level in range(1, 6)},
            model_path=str(root / "test.joblib"),
            random_state=123,
        )

        metrics = result.get("metrics") or {}
        print("synthetic_metric_scale =", metrics.get("metric_scale"))
        print("synthetic_has_comparison =", "weighting_comparison" in metrics)

        # Exercise the task's result assembly with an in-memory session.
        # Skip unfamiliar task implementations instead of running them.
        names = set(getattr(getattr(run, "__code__", None), "co_names", ()))
        required = {
            "SessionLocal", "model_path_for", "csv_delete", "PredictionJob",
            "PredictionRequest", "train_prediction_model", "to_json_compatible",
        }
        if not required.issubset(names):
            print("synthetic_task_check = skipped_unrecognized_task")
            return

        csv_path = root / "input.csv"
        data.to_csv(csv_path, index=False)
        job = SimpleNamespace(
            id=uuid4(), status="queued", input_path=str(csv_path),
            config={
                "target_column": "target", "feature_columns": ["x"],
                "categorical_columns": [], "target_levels": list(range(1, 6)),
                "target_scores": [float(i) for i in range(1, 6)],
                "random_state": 123,
            },
            result=None, error_message=None,
        )

        class MemorySession:
            def get(self, model, job_id):
                return job

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        replacements = {
            "SessionLocal": MemorySession,
            "model_path_for": lambda job_id: root / "test.joblib",
            "csv_delete": lambda path: None,
            "train_prediction_model": lambda *args, **kwargs: result,
            "_remove_partial_model": lambda path: None,
        }
        with patch.dict(namespace, replacements):
            run(str(job.id))
        saved = (job.result or {}).get("metrics") or {}
        print("synthetic_task_status =", job.status)
        print("synthetic_task_has_comparison =", "weighting_comparison" in saved)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("diagnostic_error_type =", type(exc).__name__)
        if isinstance(exc, ModuleNotFoundError):
            print("missing_module =", exc.name)
        raise SystemExit(1)
