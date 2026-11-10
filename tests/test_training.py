"""Training loop, optimizer, scheduler and train-CLI behaviour on tiny CPU models and synthetic data."""
from __future__ import annotations

import json
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from glovita.configs.data import Generic3dDatasetConfig, GenericImageDatasetConfig
from glovita.configs.optimizer import OptimizerConfig
from glovita.configs.task import TaskConfig
from glovita.configs.training import TrainingConfig
from glovita.logging.base import ExperimentLogger
from glovita.training.optimizers import build_optimizer
from glovita.training.schedulers import build_scheduler
from glovita.training.trainer import Trainer, build_metrics


class RecLogger(ExperimentLogger):
    def __init__(self):
        self.metrics: list[tuple[int | None, dict]] = []
        self.figures: list[tuple[int | None, str]] = []

    def log_config(self, payload):
        pass

    def log_metrics(self, metrics, step=None):
        self.metrics.append((step, dict(metrics)))

    def log_figure(self, name, figure, step=None):
        self.figures.append((step, name))

    def log_artifact(self, path, artifact_path=None):
        pass

    def finish(self):
        pass

    def values(self, key):
        return [m[key] for _, m in self.metrics if key in m]


class Tiny(nn.Module):
    def __init__(self, din=4, dout=3):
        super().__init__()
        self.lin = nn.Linear(din, dout)
        self.latest_aux_loss = None
        self.targets = []

    def forward(self, x, target=None):
        self.targets.append(target)
        return self.lin(x.flatten(1))


def data_cfg(kind: str, num_classes: int = 3):
    if kind == "regression":
        return GenericImageDatasetConfig(data_root_dir="/nonexistent", num_classes=1, task="Regression", subtask="regression")
    if kind == "binary":
        return GenericImageDatasetConfig(data_root_dir="/nonexistent", num_classes=1)
    return Generic3dDatasetConfig(data_root_dir="/nonexistent", num_classes=num_classes, subtask=kind)


def make_data(kind: str, num_classes: int = 3, n: int = 24, d: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    if kind == "multiclass":
        y = torch.randint(0, num_classes, (n,), generator=g)
    elif kind == "multilabel":
        y = torch.randint(0, 2, (n, num_classes), generator=g)
    elif kind == "binary":
        y = torch.randint(0, 2, (n,), generator=g)
    else:
        y = torch.randn(n, generator=g)
    return TensorDataset(x, y)


def make_trainer(tmp_path, kind="multiclass", num_classes=3, task_kw=None, train_kw=None):
    train_kw = {"epochs": 2, "precision": "no", **(train_kw or {})}
    logger = RecLogger()
    trainer = Trainer(TrainingConfig(**train_kw), TaskConfig(**(task_kw or {})), data_cfg(kind, num_classes), tmp_path, logger)
    return trainer, logger


def run(tmp_path, kind="multiclass", num_classes=3, task_kw=None, train_kw=None, model=None, dataset=None,
        batch_size=4, lr=0.1, scheduler_cfg=None, resume_from=None, seed=0):
    torch.manual_seed(seed)
    trainer, logger = make_trainer(tmp_path, kind, num_classes, task_kw, train_kw)
    dataset = dataset or make_data(kind, num_classes)
    out_dim = 1 if kind in ("regression", "binary") else num_classes
    model = model or Tiny(dout=out_dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = build_scheduler(optimizer, scheduler_cfg, trainer.cfg.epochs) if scheduler_cfg else None
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=batch_size)
    model = trainer.fit(model, optimizer, scheduler, train_loader, val_loader, resume_from=resume_from)
    return trainer, logger, model


# ---------------------------------------------------------------------------
# 1: best checkpoint metric
# ---------------------------------------------------------------------------

def test_best_checkpoint_regression_keeps_lowest_mse(tmp_path):
    trainer, logger, _ = run(tmp_path, "regression", task_kw={"metrics": ["mse", "mae"]}, train_kw={"epochs": 4}, lr=0.5)
    mse = logger.values("val_MSE")
    best = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=False)
    assert trainer._best_metric_key == "val_MSE"
    assert best["epoch"] == int(np.argmin(mse))


@pytest.mark.parametrize(
    "name, expected",
    [("F1", "val_F1"), ("val_F1", "val_F1"), ("f1", "val_F1"), ("val_loss", "val_loss"), ("loss", "val_loss"),
     ("accuracy", "val_Accuracy"), ("F1_class_2", "val_F1_class_2")],
)
def test_best_checkpoint_metric_names(tmp_path, name, expected):
    trainer, _ = make_trainer(tmp_path, task_kw={"metrics": ["acc", "f1", "f1_per_class"]}, train_kw={"best_checkpoint_metric": name})
    assert trainer._best_metric_key == expected
    assert trainer._best_higher_is_better == (expected != "val_loss")


def test_best_checkpoint_metric_default_is_first_task_metric_and_invalid_raises(tmp_path):
    trainer, _ = make_trainer(tmp_path, task_kw={"metrics": ["f1", "acc"]})
    assert trainer._best_metric_key == "val_F1"  # not the alphabetically first val_Accuracy
    with pytest.raises(ValueError, match="best_checkpoint_metric"):
        make_trainer(tmp_path, task_kw={"metrics": ["acc"]}, train_kw={"best_checkpoint_metric": "AUROC"})


def test_best_by_val_loss_is_minimised(tmp_path):
    _, logger, _ = run(tmp_path, train_kw={"epochs": 3, "best_checkpoint_metric": "val_loss"}, lr=2.0)
    best = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=False)
    assert best["epoch"] == int(np.argmin(logger.values("val_loss")))


# ---------------------------------------------------------------------------
# 2 / 3 / 17 / 22 / 23: train CLI
# ---------------------------------------------------------------------------

def _patch_cli(monkeypatch, kind="multiclass", num_classes=3):
    import glovita.cli.train as train_cli

    def fake_loaders(data, dataloading, encoder_preprocessing=None):
        ds = make_data(kind, num_classes, seed=int(data.fold or 0))
        return DataLoader(ds, batch_size=4, shuffle=True), DataLoader(ds, batch_size=4), None

    monkeypatch.setattr(train_cli, "build_dataloaders", fake_loaders)
    monkeypatch.setattr(train_cli, "_build_model", lambda config: Tiny(dout=num_classes))
    monkeypatch.setattr(train_cli, "apply_peft", lambda model, peft: model)
    monkeypatch.setattr(train_cli, "_collect_runtime_metadata", lambda *a, **k: {"resolved": {}})
    return train_cli


def _root_config(tmp_path, **training):
    from glovita.configs.model import ClassificationHeadConfig, ModelConfig, PrecomputedEncoderConfig
    from glovita.configs.root import RootConfig

    return RootConfig(
        data=data_cfg("multiclass"),
        model=ModelConfig(encoder=PrecomputedEncoderConfig(feature_dim=4), head=ClassificationHeadConfig()),
        logger={"backend": "none"},
        exp_dir=tmp_path,
        task=TaskConfig(metrics=["acc"], mixup=True),
        training=TrainingConfig(**{"epochs": 2, "precision": "no", **training}),
        optimizer=OptimizerConfig(lr=0.1, warmup_epochs=0),
    )


def test_cli_writes_fold_config_and_seeds_numpy(tmp_path, monkeypatch):
    train_cli = _patch_cli(monkeypatch)
    config = _root_config(tmp_path, cv_folds=2, seed=3)
    train_cli.main(config)
    runs = sorted((tmp_path / "generic_3d_dataset").glob("*/*/config.json"))
    assert [json.loads(p.read_text())["data"]["fold"] for p in runs] == ["0", "1"]
    assert not (tmp_path / "mlflow").exists()  # no MLflow store without the MLflow logger

    # mixup draws lambda with numpy: identical seeds must give identical runs
    losses = []
    for sub in ("a", "b"):
        train_cli.main(_root_config(tmp_path / sub, seed=3))
        metrics = json.loads(next((tmp_path / sub).glob("*/*/0/metrics.json")).read_text())
        losses.append([row["train_loss"] for row in metrics["train"]])
    assert losses[0] == losses[1]


def test_cli_resume_true_needs_group_and_continues(tmp_path, monkeypatch):
    train_cli = _patch_cli(monkeypatch)
    with pytest.raises(ValueError, match="logger.group"):
        train_cli.main(_root_config(tmp_path, resume=True))

    # NoLoggerConfig has no group: resume by path instead
    train_cli.main(_root_config(tmp_path, seed=0))
    run_dir = next(tmp_path.glob("generic_3d_dataset/*/0"))
    last = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)
    assert last["epoch"] == 1
    # finished run: skipped
    train_cli.main(_root_config(tmp_path, seed=0, resume=run_dir))
    # more epochs: continues in the same directory
    train_cli.main(_root_config(tmp_path, seed=0, resume=run_dir, epochs=3))
    history = json.loads((run_dir / "metrics.json").read_text())
    assert [row["epoch"] for row in history["train"]] == [0, 1, 2]
    assert torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)["epoch"] == 2


def test_resolve_run_dir_resume_true_starts_fresh_then_resumes(tmp_path, monkeypatch):
    train_cli = _patch_cli(monkeypatch)
    config = _root_config(tmp_path, resume=True)
    run_dir, checkpoint, finished = train_cli.resolve_run_dir(config, "0", "mygroup")
    assert run_dir == tmp_path / "generic_3d_dataset" / "mygroup" / "0" and checkpoint is None and not finished
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.save({"epoch": 0}, run_dir / "checkpoints" / "last.pt")
    assert train_cli.resolve_run_dir(config, "0", "mygroup") == (run_dir, run_dir / "checkpoints" / "last.pt", False)
    with pytest.raises(FileNotFoundError):
        train_cli.resolve_run_dir(_root_config(tmp_path, resume=tmp_path / "missing"), "0", "g")


def test_on_main_process_single_process_returns_and_raises():
    from glovita.cli.train import on_main_process

    assert on_main_process(lambda: 41 + 1) == 42
    with pytest.raises(KeyError):
        on_main_process(lambda: {}["x"])


_DDP_SCRIPT = r'''
import json, os, sys, torch
from pathlib import Path
sys.path.insert(0, {src!r}); sys.path.insert(0, {tests!r})
import test_training as T
from glovita.cli import train as train_cli
class MP:  # minimal monkeypatch
    def setattr(self, obj, name, value): setattr(obj, name, value)
T._patch_cli(MP())
train_cli.main(T._root_config(Path({tmp!r}), val_steps_per_epoch=1, seed=0))
'''


def test_ddp_two_processes_share_one_run_dir(tmp_path):
    import shutil
    import subprocess
    import sys

    torchrun = Path(sys.executable).parent / "torchrun"
    if not torchrun.exists() and shutil.which("torchrun") is None:
        pytest.skip("torchrun not available")
    script = tmp_path / "ddp.py"
    out = tmp_path / "exp"
    script.write_text(_DDP_SCRIPT.format(
        src=str(Path(__file__).resolve().parents[1] / "src"), tests=str(Path(__file__).resolve().parent), tmp=str(out)
    ))
    env = {**__import__("os").environ, "ACCELERATE_USE_CPU": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    result = subprocess.run(
        [str(torchrun if torchrun.exists() else "torchrun"), "--nproc_per_node=2", "--master_port=29531", str(script)],
        env=env, capture_output=True, text=True, timeout=240,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    groups = list((out / "generic_3d_dataset").iterdir())
    assert len(groups) == 1 and [p.name for p in groups[0].iterdir()] == ["0"]
    run_dir = groups[0] / "0"
    assert (run_dir / "final_val_metrics.json").exists() and (run_dir / "config.json").exists()


# ---------------------------------------------------------------------------
# 4 / 12: optimizer parameter groups, Muon
# ---------------------------------------------------------------------------

def _vit_model():
    timm = pytest.importorskip("timm")
    from glovita.models.factory import ComposedModel

    vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=32, depth=2, reg_tokens=1)

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = vit
            self.output_dim = 192

        def forward_features(self, x):
            return self.model.forward_features(x)

    model = ComposedModel(Enc(), nn.Linear(192, 5), "cls_token")
    model.adapter = nn.Parameter(torch.zeros(3))  # e.g. a PEFT parameter outside model.model
    return model


def _names(model):
    """Parameter name → parameter, with backbone names as 'model.<vit name>'."""
    names = {f"model.{n}": p for n, p in model.model.named_parameters()}
    names.update({n: p for n, p in model.named_parameters() if not n.startswith(("model.", "encoder."))})
    return names


def test_layer_wise_decay_covers_head_adapters_and_tokens():
    model = _vit_model()
    opt = build_optimizer(model, OptimizerConfig(lr=1.0, weight_decay=0.1, layer_wise_lr_decay=0.5, undecay_norm=True))
    group_of = {id(p): g for g in opt.param_groups for p in g["params"]}
    names = _names(model)
    assert set(group_of) == {id(p) for p in model.parameters()}
    lr = {n: group_of[id(p)]["lr"] for n, p in names.items()}
    wd = {n: group_of[id(p)]["weight_decay"] for n, p in names.items()}
    # 2 blocks: depth 0 → 0.5^3, block i → 0.5^(2 - i), final norm and outside the backbone → 1
    assert lr["model.cls_token"] == lr["model.pos_embed"] == lr["model.reg_token"] == lr["model.patch_embed.proj.weight"] == 0.125
    assert lr["model.blocks.0.attn.qkv.weight"] == 0.25 and lr["model.blocks.1.attn.qkv.weight"] == 0.5
    assert lr["model.norm.weight"] == lr["cls_head.weight"] == lr["adapter"] == 1.0
    assert wd["model.blocks.0.attn.qkv.weight"] == wd["cls_head.weight"] == 0.1
    assert wd["model.blocks.0.attn.qkv.bias"] == wd["model.cls_token"] == wd["model.pos_embed"] == wd["model.norm.weight"] == 0.0


def test_undecay_norm_by_shape_and_tokens():
    model = _vit_model()
    opt = build_optimizer(model, OptimizerConfig(lr=1.0, weight_decay=0.1, undecay_norm=True))
    wd = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    names = _names(model)
    assert wd[id(names["model.cls_token"])] == wd[id(names["model.pos_embed"])] == wd[id(names["model.blocks.0.norm1.weight"])] == 0.0
    assert wd[id(names["model.blocks.0.mlp.fc1.weight"])] == wd[id(names["model.patch_embed.proj.weight"])] == 0.1


def test_muon_hybrid(monkeypatch):
    with pytest.raises(RuntimeError, match="torch.optim.Muon"):
        if hasattr(torch.optim, "Muon"):
            raise RuntimeError("torch.optim.Muon available")
        build_optimizer(Tiny(), OptimizerConfig(name="Muon"))

    class FakeMuon(torch.optim.SGD):
        def __init__(self, params, lr, weight_decay, momentum, nesterov, ns_coefficients, eps, ns_steps, adjust_lr_fn):
            super().__init__(params, lr=lr, weight_decay=weight_decay, momentum=momentum)
            assert all(p.ndim == 2 for g in self.param_groups for p in g["params"])

    monkeypatch.setattr(torch.optim, "Muon", FakeMuon, raising=False)
    model = _vit_model()
    opt = build_optimizer(model, OptimizerConfig(name="Muon", lr=0.5))
    muon, adamw = opt.optimizers
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    names = _names(model)
    assert id(names["model.blocks.0.attn.qkv.weight"]) in muon_ids
    assert not muon_ids & {id(names[n]) for n in ("cls_head.weight", "model.pos_embed", "model.blocks.0.attn.qkv.bias")}
    scheduler = build_scheduler(opt, OptimizerConfig(lr=0.5, warmup_epochs=1), 4)
    assert muon.param_groups[0]["lr"] == adamw.param_groups[0]["lr"] == 0.25  # the scheduler reaches both
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    opt.step()
    scheduler.step()
    opt.load_state_dict(opt.state_dict())


# ---------------------------------------------------------------------------
# 5 / 15: gradient clipping, non-finite losses
# ---------------------------------------------------------------------------

def test_clip_only_on_sync_steps(tmp_path, monkeypatch):
    from accelerate import Accelerator

    calls = []
    original = Accelerator.clip_grad_norm_

    def spy(self, parameters, max_norm, *args, **kwargs):
        calls.append(self.sync_gradients)
        return original(self, parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(Accelerator, "clip_grad_norm_", spy)
    run(tmp_path, train_kw={"epochs": 1, "gradient_accumulation_steps": 2, "gradient_clip_val": 1.0})
    assert calls == [True, True, True]  # 6 micro-batches, 3 optimizer steps


class NaNOnce(Tiny):
    """Returns NaN logits for the first `bad` training forward passes."""

    def __init__(self, bad=1, **kwargs):
        super().__init__(**kwargs)
        self.bad = bad

    def forward(self, x, target=None):
        out = super().forward(x, target)
        if self.training and self.bad > 0:
            self.bad -= 1
            return out * float("nan")
        return out


def test_nan_loss_skips_step_and_aborts_after_patience(tmp_path):
    _, logger, model = run(tmp_path / "a", model=NaNOnce(bad=1), train_kw={"epochs": 1})
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert math.isfinite(logger.values("train_loss")[0])
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        run(tmp_path / "b", model=NaNOnce(bad=Trainer.NAN_PATIENCE), train_kw={"epochs": 1})


# ---------------------------------------------------------------------------
# 6: torch.compile checkpoints
# ---------------------------------------------------------------------------

def test_checkpoint_of_compiled_model_has_plain_keys(tmp_path):
    trainer, _ = make_trainer(tmp_path)
    model = Tiny()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    compiled, optimizer = trainer.accelerator.prepare(torch.compile(model), optimizer)
    state = trainer._checkpoint_state(compiled, optimizer, 0)
    assert list(state["model"]) == ["lin.weight", "lin.bias"]
    assert trainer._unwrap(compiled) is model


# ---------------------------------------------------------------------------
# 7: mixup
# ---------------------------------------------------------------------------

class AuxModel(Tiny):
    def forward(self, x, target=None):
        self.latest_aux_loss = torch.tensor(100.0)
        return super().forward(x, target)


@pytest.mark.parametrize("kind", ["multiclass", "multilabel", "regression", "binary"])
def test_mixup_runs_on_cpu_for_all_tasks(tmp_path, kind):
    metrics = {"regression": ["mse"]}.get(kind, ["acc"])
    _, logger, _ = run(tmp_path, kind, task_kw={"mixup": True, "metrics": metrics}, train_kw={"epochs": 1})
    assert math.isfinite(logger.values("train_loss")[0])


def test_mixup_keeps_aux_loss_and_passes_target(tmp_path):
    model = AuxModel()
    _, logger, _ = run(tmp_path, model=model, task_kw={"mixup": True}, train_kw={"epochs": 1}, lr=0.0)
    assert logger.values("train_loss")[0] > 100
    assert all(t is not None for t in model.targets)


def test_mixup_bce_uses_mixed_soft_targets(tmp_path):
    from glovita.augmentation.mixup import mixup_data, mixup_targets

    x = torch.randn(6, 4)
    y = torch.randint(0, 2, (6, 3))
    mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=0.4)
    assert mixed_x.device == x.device
    soft = mixup_targets(y_a, y_b, lam)
    assert soft.dtype == torch.float32 and torch.allclose(soft, lam * y_a + (1 - lam) * y_b.float())


# ---------------------------------------------------------------------------
# 8 / 13: confusion matrices and scatter plots
# ---------------------------------------------------------------------------

def test_conf_mats_in_both_modes_without_sanity_leak(tmp_path, monkeypatch):
    from glovita.metrics.conf_mat import ConfusionMatrix

    counts = []
    original = ConfusionMatrix.log_to_logger

    def spy(self, split, logger, step=None):
        counts.append((split, int(self.mat.sum())))
        return original(self, split, logger, step)

    monkeypatch.setattr(ConfusionMatrix, "log_to_logger", spy)
    for mode in ("epochwise", "stepwise"):
        counts.clear()
        run(tmp_path / mode, task_kw={"result_plot": "all", "metric_computation_mode": mode},
            train_kw={"epochs": 1, "num_sanity_val_steps": 2})
        assert counts == [("train", 24), ("val", 24)]


def test_multilabel_result_plot_logs_per_label_matrices(tmp_path):
    _, logger, _ = run(tmp_path, "multilabel", task_kw={"result_plot": "all", "metrics": ["acc"]}, train_kw={"epochs": 2})
    names = [name for _, name in logger.figures]
    assert names.count("val_ConfusionMatrix_per_label") == 2 and names.count("train_ConfusionMatrix_per_label") == 2


@pytest.mark.parametrize("mode", ["epochwise", "stepwise"])
def test_regression_scatter_for_train_and_val(tmp_path, mode):
    trainer, logger, _ = run(tmp_path, "regression", task_kw={"metrics": ["mse"], "result_plot": "all", "metric_computation_mode": mode})
    assert [name for _, name in logger.figures] == ["Train_Scatterplot", "Val_Scatterplot"] * 2
    assert trainer.train_preds == [] and trainer.val_preds == []  # reset after logging


# ---------------------------------------------------------------------------
# 9: schedulers
# ---------------------------------------------------------------------------

def _lrs(epochs, **kw):
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scheduler = build_scheduler(opt, OptimizerConfig(lr=1.0, **kw), epochs)
    out = []
    for _ in range(epochs):
        out.append(round(opt.param_groups[0]["lr"], 4))
        opt.step()
        scheduler.step()
    return out, [str(w.message) for w in caught]


def test_warmup_clamped_and_applied_to_all_schedulers():
    lrs, caught = _lrs(10)  # default warmup 10 → clamped to 5
    assert any("warmup_epochs" in m for m in caught)
    assert lrs[:6] == [round(i / 6, 4) for i in range(1, 6)] + [1.0] and lrs[-1] < lrs[6]
    assert _lrs(8, warmup_epochs=2)[0] == [0.3333, 0.6667, 1.0, 0.9330, 0.75, 0.5, 0.25, 0.067]
    step, _ = _lrs(10, scheduler="Step", warmup_epochs=2)
    assert step == [0.3333, 0.6667, 1.0, 1.0, 0.1, 0.1, 0.01, 0.01, 0.001, 0.001]
    multi, _ = _lrs(3, scheduler="MultiStep", warmup_epochs=0)
    assert multi == [1.0, 0.1, 0.01]  # milestones 1 and 2 (1/2 and 3/4 of 3 epochs)
    multi, _ = _lrs(2, scheduler="MultiStep", warmup_epochs=0)
    assert multi == [1.0, 0.1]  # duplicate milestones [1, 1] decay once
    assert _lrs(1, scheduler="MultiStep", warmup_epochs=0)[0] == [1.0]


# ---------------------------------------------------------------------------
# 10 / 24 / 19: single-logit binary, loss weights, label smoothing
# ---------------------------------------------------------------------------

def test_single_logit_binary_classification(tmp_path):
    trainer, logger, _ = run(
        tmp_path, "binary",
        task_kw={"metrics": ["acc", "auroc", "balanced_acc", "f1_per_class"], "result_plot": "val", "pos_weight": 2.0},
    )
    assert isinstance(trainer.criterion, nn.BCEWithLogitsLoss) and trainer.criterion.pos_weight.tolist() == [2.0]
    last = logger.metrics[-1][1]
    assert {"val_Accuracy", "val_AUROC", "val_Balanced_Accuracy", "val_F1_class_0", "val_F1_class_1"} <= set(last)
    assert trainer.val_conf_mat.num_classes == 2
    assert ("val_ConfusionMatrix_absolute" in [name for _, name in logger.figures])


def test_regression_single_output_still_uses_mse(tmp_path):
    trainer, logger, _ = run(tmp_path, "regression", task_kw={"metrics": ["mse", "mae"]})
    assert isinstance(trainer.criterion, nn.MSELoss) and "val_MAE" in logger.metrics[-1][1]


def test_balanced_class_weights_and_pos_weight(tmp_path):
    y = torch.tensor([0] * 6 + [1] * 3 + [2] * 3)
    ds = TensorDataset(torch.randn(12, 4), y)
    trainer, _, _ = run(tmp_path / "ce", dataset=ds, task_kw={"class_weights": "balanced"}, train_kw={"epochs": 1})
    assert torch.allclose(trainer.criterion.weight, torch.tensor([12 / 18, 12 / 9, 12 / 9]))

    y = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 0]])
    ds = TensorDataset(torch.randn(4, 4), y)
    trainer, _, _ = run(tmp_path / "bce", "multilabel", 2, dataset=ds, task_kw={"pos_weight": "balanced", "metrics": ["acc"]}, train_kw={"epochs": 1})
    assert torch.allclose(trainer.criterion.pos_weight, torch.tensor([1.0, 3.0]))


def test_loss_weight_validation():
    with pytest.raises(ValueError, match="entries"):
        TaskConfig(class_weights=[1.0, 2.0]).check_against_data("Classification", "multiclass", 3)
    with pytest.raises(ValueError, match="pos_weight"):
        TaskConfig(class_weights=[1.0, 2.0]).check_against_data("Classification", "multilabel", 2)
    with pytest.raises(ValueError, match="class_weights"):
        TaskConfig(pos_weight=2.0).check_against_data("Classification", "multiclass", 3)
    TaskConfig(pos_weight=[2.0]).check_against_data("Classification", "multiclass", 1)  # single-logit binary


def test_label_smoothing_applies_to_bce(tmp_path):
    trainer, _ = make_trainer(tmp_path, "multilabel", task_kw={"label_smoothing": 0.2, "metrics": ["acc"]})
    logits = torch.tensor([[2.0, -1.0]])
    target = torch.tensor([[1.0, 0.0]])
    expected = nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([[0.9, 0.1]]))
    assert torch.allclose(trainer._loss(logits, target), expected)


# ---------------------------------------------------------------------------
# 11: metric validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "metrics, kind, num_classes, match",
    [(["mse"], "multiclass", 3, "regression metrics"), (["acc"], "regression", 1, "classification metrics"),
     (["top5acc"], "multiclass", 3, "more than 5"), (["top5acc"], "multilabel", 8, "multiclass")],
)
def test_metric_validation(tmp_path, metrics, kind, num_classes, match):
    with pytest.raises(ValueError, match=match):
        make_trainer(tmp_path, kind, num_classes, task_kw={"metrics": metrics})
    with pytest.raises(ValueError, match=match):
        build_metrics(TaskConfig(metrics=metrics), data_cfg(kind, num_classes), prefix="")


def test_root_config_validates_metrics(tmp_path):
    from pydantic import ValidationError

    config = _root_config(tmp_path)
    with pytest.raises(ValidationError, match="regression metrics"):
        type(config).model_validate({**config.model_dump(), "task": {"metrics": ["mse"]}})


# ---------------------------------------------------------------------------
# 14 / 16: progress bars
# ---------------------------------------------------------------------------

def test_plain_tqdm_is_time_throttled_and_epochwise_skips_running_metrics(tmp_path, monkeypatch):
    from glovita.training import trainer as trainer_module

    trainer, _ = make_trainer(tmp_path)
    monkeypatch.setattr(trainer_module.sys.stderr, "isatty", lambda: False, raising=False)
    pbar = trainer._make_progress([1, 2, 3], "x")
    assert isinstance(pbar, trainer_module._TimedTqdm)
    assert pbar.wants_postfix() and not pbar.wants_postfix()

    computed = []
    monkeypatch.setattr(trainer.train_metrics, "compute", lambda: computed.append(1) or {})
    assert set(trainer._progress_postfix(torch.tensor(1.0), trainer.train_metrics, "train")) == {"split", "loss"}
    assert computed == []
    trainer.task = trainer.task.model_copy(update={"metric_computation_mode": "stepwise"})
    trainer._progress_postfix(torch.tensor(1.0), trainer.train_metrics, "train")
    assert computed == [1]


# ---------------------------------------------------------------------------
# 18: sample-weighted loss, empty loader
# ---------------------------------------------------------------------------

def test_logged_loss_is_sample_weighted(tmp_path):
    ds = make_data("multiclass", n=5)
    trainer, logger, model = run(tmp_path, dataset=ds, train_kw={"epochs": 1}, lr=0.0)
    x, y = ds.tensors
    expected = nn.functional.cross_entropy(model(x), y).item()
    assert logger.values("val_loss")[0] == pytest.approx(expected, rel=1e-5)


def test_empty_loader_does_not_divide_by_zero(tmp_path):
    trainer, logger = make_trainer(tmp_path, train_kw={"epochs": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer._finish_split("val", 0, torch.zeros(()), 0)
    assert math.isnan(logger.values("val_loss")[0])


# ---------------------------------------------------------------------------
# 20: per-epoch validation subset
# ---------------------------------------------------------------------------

def test_val_steps_use_fixed_random_subset(tmp_path):
    trainer, _ = make_trainer(tmp_path, train_kw={"val_steps_per_epoch": 2})
    loader = DataLoader(make_data("multiclass", n=40), batch_size=4)
    subset = trainer._val_subset_loader(loader, 2)
    again = trainer._val_subset_loader(loader, 2)
    assert len(subset.dataset) == 8 and subset.dataset.indices == again.dataset.indices
    assert subset.dataset.indices != list(range(8))
    _, logger, _ = run(tmp_path / "run", dataset=make_data("multiclass", n=40), train_kw={"epochs": 1, "val_steps_per_epoch": 2})
    assert (tmp_path / "run" / "final_val_metrics.json").exists()


# ---------------------------------------------------------------------------
# 21: add_log flags
# ---------------------------------------------------------------------------

def test_add_log_bare_flag_does_not_swallow_next_option():
    from glovita.configs.cli import _extract_add_log_args

    remaining, add_log = _extract_add_log_args(["--add_log.debug", "--training.epochs", "3", "--add_log.note", "x", "--add_log.last"])
    assert remaining == ["--training.epochs", "3"]
    assert add_log == {"debug": True, "note": "x", "last": True}


# ---------------------------------------------------------------------------
# 22: MLflow store only for the MLflow logger
# ---------------------------------------------------------------------------

def test_default_mlflow_uri_has_no_side_effect(tmp_path):
    config = _root_config(tmp_path)
    assert config.default_mlflow_tracking_uri.endswith("/mlflow")
    assert not (tmp_path / "mlflow").exists()


# ---------------------------------------------------------------------------
# 23 / 25: resume, checkpoint files
# ---------------------------------------------------------------------------

def _resume_kwargs():
    return dict(task_kw={"mixup": True}, scheduler_cfg=OptimizerConfig(lr=0.1, warmup_epochs=1), lr=0.1)


def test_resume_continues_exactly(tmp_path, monkeypatch):
    random.seed(0)
    np.random.seed(0)
    _, logger_full, model_full = run(tmp_path / "full", train_kw={"epochs": 4}, **_resume_kwargs())

    random.seed(0)
    np.random.seed(0)
    original = Trainer._train_epoch

    def interrupted(self, model, optimizer, loader, epoch):
        if epoch == 2:
            raise KeyboardInterrupt
        return original(self, model, optimizer, loader, epoch)

    monkeypatch.setattr(Trainer, "_train_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "resumed", train_kw={"epochs": 4}, **_resume_kwargs())
    monkeypatch.setattr(Trainer, "_train_epoch", original)
    last = tmp_path / "resumed" / "checkpoints" / "last.pt"
    assert torch.load(last, weights_only=False)["epoch"] == 1

    # a new process would start with other RNG states: they must come from last.pt
    random.seed(123)
    np.random.seed(123)
    _, logger_resumed, model_resumed = run(tmp_path / "resumed", train_kw={"epochs": 4}, resume_from=last, seed=99, **_resume_kwargs())
    for a, b in zip(model_full.state_dict().values(), model_resumed.state_dict().values()):
        assert torch.equal(a, b)
    full = json.loads((tmp_path / "full" / "metrics.json").read_text())
    resumed = json.loads((tmp_path / "resumed" / "metrics.json").read_text())
    assert full == resumed
    assert logger_resumed.values("epoch")[0] == 2


def test_only_last_and_best_checkpoints_by_default(tmp_path):
    run(tmp_path, train_kw={"epochs": 2})
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == ["best.pt", "last.pt"]
    state = torch.load(tmp_path / "checkpoints" / "last.pt", weights_only=False)
    assert {"model", "optimizer", "scheduler", "scaler", "epoch", "best_metric", "rng_states"} <= set(state)


def test_cli_without_cv_keeps_data_fold_unset(tmp_path, monkeypatch):
    train_cli = _patch_cli(monkeypatch)
    seen = []
    original = train_cli.build_dataloaders
    monkeypatch.setattr(train_cli, "build_dataloaders", lambda data, *a, **k: seen.append(data.fold) or original(data, *a, **k))
    train_cli.main(_root_config(tmp_path))
    run_dir = next(tmp_path.glob("generic_3d_dataset/*/0"))
    assert seen == [None] and json.loads((run_dir / "config.json").read_text())["data"]["fold"] is None


def test_cli_parses_new_union_fields():
    from glovita.configs.cli import parse_root_cli
    from glovita.configs.root import RootConfig

    base = ["data:generic3d_dataset_config", "--data.data_root_dir", "/x", "--data.num_classes", "3", "--data.subtask", "multiclass",
            "model.encoder:precomputed_encoder_config", "--model.encoder.feature_dim", "4"]
    # options of the root config come before the subcommands
    config = parse_root_cli(RootConfig, ["--training.resume", "/runs/g/0", "--task.class_weights", "balanced"] + base)
    assert config.training.resume == Path("/runs/g/0") and config.task.class_weights == "balanced"
    config = parse_root_cli(RootConfig, ["--training.resume", "True", "--task.class_weights", "1", "2", "3"] + base)
    assert config.training.resume is True and config.task.class_weights == [1.0, 2.0, 3.0]


def test_layerwise_lr_decay_finds_hugging_face_blocks():
    """Layer-wise decay works on any transformer backbone: HF DINOv2 blocks are found by structure, the head is optimised."""
    from transformers import Dinov2Config, Dinov2Model

    from glovita.configs.optimizer import OptimizerConfig
    from glovita.training.optimizers import build_optimizer

    class Composed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=3, num_attention_heads=2, intermediate_size=32,
                                                  image_size=16, patch_size=4))
            self.cls_head = torch.nn.Linear(16, 2)

    model = Composed()
    optimizer = build_optimizer(model, OptimizerConfig(layer_wise_lr_decay=0.5, lr=1.0))
    lr = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert len(lr) == sum(p.requires_grad for p in model.parameters())  # nothing left out, incl. the head
    assert lr[id(named["cls_head.weight"])] == 1.0
    assert lr[id(named["model.embeddings.cls_token"])] == 0.5**4  # depth 0 of 3 blocks + 1
    assert lr[id(named["model.encoder.layer.0.norm1.weight"])] == 0.5**3
    assert lr[id(named["model.encoder.layer.2.mlp.fc2.weight"])] == 0.5
    assert lr[id(named["model.layernorm.weight"])] == 1.0
