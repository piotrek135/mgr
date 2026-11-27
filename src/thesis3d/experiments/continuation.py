"""Core method extracted from the completed thesis experiments; no import-time jobs."""
from __future__ import annotations


import math

from pathlib import Path

from mmengine.hooks import Hook

from mmengine.registry import HOOKS

from mmengine.runner import Runner

class SPDContinuationRunner(Runner):
    def resume(self, filename, resume_optimizer=True, resume_param_scheduler=True, map_location="default"):
        # The old scheduler ends at epoch 4. It is intentionally not resumed;
        # optimizer moments and global epoch/iteration counters ARE resumed.
        return super().resume(filename, resume_optimizer=True,
                              resume_param_scheduler=False, map_location=map_location)

def base_lr_for_epoch(epoch_one_based, settings):
    if not settings["source_epoch"] < epoch_one_based <= settings["final_epoch"]:
        raise ValueError(f"Unexpected continuation epoch: {epoch_one_based}")
    return settings["base_lr"] * (settings["gamma"] if epoch_one_based >= settings["decay_from_epoch"] else 1.)

def optimizer_summary(optimizer):
    steps = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is not None:
            steps.append(float(step.item() if hasattr(step, "item") else step))
    return {"states": len(optimizer.state), "groups": len(optimizer.param_groups),
            "minimum_step": min(steps) if steps else None, "maximum_step": max(steps) if steps else None,
            "learning_rates": [float(g["lr"]) for g in optimizer.param_groups]}

@HOOKS.register_module()
class SPDContinuationHook(Hook):
    priority = "VERY_HIGH"

    def __init__(self, settings, group_scales, signature):
        self.settings, self.group_scales, self.signature = settings, group_scales, signature

    def before_train(self, runner):
        from thesis3d.io import write_json as save_json, read_json
        if not self.settings["source_epoch"] <= runner.epoch <= self.settings["final_epoch"]:
            raise RuntimeError(f"Resume counter is wrong: {runner.epoch}")
        summary = optimizer_summary(runner.optim_wrapper.optimizer)
        if summary["states"] == 0 or summary["minimum_step"] is None or summary["minimum_step"] <= 0:
            raise RuntimeError("Optimizer state was not restored")
        path = Path(runner.work_dir) / "resume_history.json"
        records = read_json(path) if path.is_file() else []
        records.append({"signature": self.signature, "resumed_completed_epoch": runner.epoch,
                        "resumed_iter": runner.iter, "optimizer": summary,
                        "old_param_scheduler_restored": False})
        save_json(path, records)
        runner.logger.info(f"SPD continuation: restored epoch={runner.epoch}, iter={runner.iter}, "
                           f"optimizer states={summary['states']}; old scheduler disabled")

    def before_train_epoch(self, runner):
        from thesis3d.io import write_json as save_json
        epoch = runner.epoch + 1
        base = base_lr_for_epoch(epoch, self.settings)
        groups = runner.optim_wrapper.optimizer.param_groups
        if len(groups) != len(self.group_scales):
            raise RuntimeError("Optimizer parameter-group layout changed")
        for group, scale in zip(groups, self.group_scales):
            group["lr"] = base * scale
        path = Path(runner.work_dir) / "lr_schedule" / f"epoch_{epoch}.json"
        save_json(path, {"signature": self.signature, "epoch": epoch, "base_lr": base,
                         "group_lrs": [float(g["lr"]) for g in groups]})
        runner.logger.info(f"SPD continuation: absolute epoch {epoch}, base LR={base:.8g}")

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for key, value in (outputs or {}).items():
            if "loss" in key:
                number = float(value.detach().item() if hasattr(value, "detach") else value)
                if not math.isfinite(number):
                    raise FloatingPointError(f"Non-finite training loss: {key}={number}")

    def after_val_epoch(self, runner, metrics=None):
        from thesis3d.io import write_json as save_json, sha256
        from thesis3d.evaluation.rotated_iou import VERSION
        # EpochBasedTrainLoop increments its counter BEFORE invoking ValLoop.
        epoch = runner.epoch
        checkpoint = Path(runner.work_dir) / f"epoch_{epoch}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Expected checkpoint before validation completion: {checkpoint}")
        values = {str(k): float(v) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError("Non-finite validation metric")
        save_json(Path(runner.work_dir).parent.parent / "validation" / self.settings["model"] / f"continued_epoch{epoch}.json", {
            "signature": self.signature, "candidate": f"continued_epoch{epoch}", "epoch": epoch,
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "split": "development",
            "metrics": values, "iou_version": VERSION, "clockwise": False})
