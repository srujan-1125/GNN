"""Method-level checks: every method runs, no test-label leakage, and method-specific fidelity."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from common.data import load_dataset
from common.methods import (ALL_METHODS, METHODS, REFERENCES, run_experiment, renode_weights, resolve_hparams,
                            EdgeDecoder, edge_recon_loss, run_M17, run_M18, set_seed)
from common.models import APPNPNet
from tests.conftest import real_available

FAST = {"epochs": 12, "patience": 50, "pretrain_epochs": 3, "warmup": 3}


def test_registry_has_20_methods_and_3_references():
    assert sorted(METHODS) == [f"M{i:02d}" for i in range(1, 21)]
    assert sorted(REFERENCES) == ["B01", "B02", "B03"]


@pytest.mark.parametrize("mid", list(ALL_METHODS))
def test_every_method_runs(synth, mid):
    d = load_dataset(synth["id"], split_id=0)
    m = run_experiment(mid, d, seed=42, hp_overrides=FAST, use_tuned=False)
    assert 0.0 <= m["macro_f1"] <= 100.0
    assert len(m["confusion_matrix"]) == d.num_classes
    assert m["hparams"]["lr"] > 0 and "diagnostics" in m
    if ALL_METHODS[mid].get("trainable", True):
        assert 1 <= m["selected_epoch"] <= m["epochs_run"] <= FAST["epochs"]


@pytest.mark.parametrize("mid", ["M01", "M09", "M10", "M18", "M20", "B01"])
def test_test_labels_never_used(synth, mid):
    """Permuting TEST labels must not change a single prediction (no leakage through training/selection)."""
    d = load_dataset(synth["id"], split_id=0)
    d2 = d.clone()
    te = torch.where(d.test_mask)[0]
    d2.y = d.y.clone()
    d2.y[te] = d.y[te][torch.randperm(len(te), generator=torch.Generator().manual_seed(0))]
    a = run_experiment(mid, d, seed=7, hp_overrides=FAST, use_tuned=False)
    b = run_experiment(mid, d2, seed=7, hp_overrides=FAST, use_tuned=False)
    assert a["selected_epoch"] == b["selected_epoch"] and a["best_val_f1"] == b["best_val_f1"]
    # predicted label distribution on the test set is identical (labels differ, predictions do not)
    pa = np.array(a["confusion_matrix"]).sum(0)
    pb = np.array(b["confusion_matrix"]).sum(0)
    assert (pa == pb).all()


def test_early_stopping(synth):
    d = load_dataset(synth["id"], split_id=0)
    m = run_experiment("M01", d, seed=1, hp_overrides={"epochs": 400, "patience": 5}, use_tuned=False)
    # stops at the first epoch >= min_epochs (100) that is `patience` epochs after the best one
    assert m["epochs_run"] < 400 and m["epochs_run"] == max(100, m["selected_epoch"] + 5)


def test_m06_balances_with_multiplicity(synth):
    d = load_dataset(synth["id"], split_id=0)
    m = run_experiment("M06", d, seed=1, hp_overrides={**FAST, "target_ratio": 1.0}, use_tuned=False)
    n_max = int(np.bincount(d.y[d.train_mask].numpy()).max())
    assert m["diagnostics"]["oversampled_train_size"] == n_max * d.num_classes


def test_synthetic_methods_balance_classes(synth):
    d = load_dataset(synth["id"], split_id=0)
    counts = np.bincount(d.y[d.train_mask].numpy())
    for mid in ["M08", "M09", "M10"]:
        m = run_experiment(mid, d, seed=1, hp_overrides=FAST, use_tuned=False)
        per = np.array(m["diagnostics"]["synthetic_per_class"])
        assert per[np.argmax(counts)] == 0
        assert np.allclose(per + counts, counts.max(), atol=1)


def test_renode_low_conflict_gets_high_weight(synth):
    d = load_dataset(synth["id"], split_id=0)
    tr, w, totoro = renode_weights(d)
    order = torch.argsort(totoro)
    assert torch.all(w[order][:-1] >= w[order][1:] - 1e-6)     # weight is non-increasing in conflict
    assert abs(float(w.max()) - 1.5) < 1e-4 and abs(float(w.min()) - 0.5) < 1e-4


def test_graphsmote_edge_loss_trains_encoder_and_decoder():
    torch.manual_seed(0)
    h = torch.randn(50, 16, requires_grad=True)
    ei = torch.randint(0, 50, (2, 200))
    dec = EdgeDecoder(16)
    edge_recon_loss(dec, h, ei).backward()
    assert dec.S.grad is not None and dec.S.grad.abs().sum() > 0
    assert h.grad.abs().sum() > 0


def test_appnp_has_no_edge_dropout_by_default():
    hp = resolve_hparams("M15", use_tuned=False)
    assert hp["edge_dropout"] == 0.0
    assert APPNPNet(8, 8, 2).prop.dropout == 0.0


@pytest.mark.skipif(not real_available("D03"), reason="needs prepared/D03_features.npz")
def test_m18_differs_from_m17_on_aptos():
    """M18's class quota + cluster check must produce a different, more class-balanced pseudo-label set."""
    d = load_dataset("d03_aptos", split_id=0)
    stats = {}
    for name, fn, mid in [("m17", run_M17, "M17"), ("m18", run_M18, "M18")]:
        set_seed(42)
        hp = resolve_hparams(mid, use_tuned=False, overrides={"epochs": 40, "patience": 100})
        res = fn(d, hp, np.random.RandomState(42))
        stats[name] = np.array(res["diag_at_best"]["cumulative"]["accepted_per_class"], dtype=float)
    assert not np.array_equal(stats["m17"], stats["m18"])
    share = {k: v.max() / max(v.sum(), 1) for k, v in stats.items()}
    assert share["m18"] < share["m17"]          # majority class dominates M18 less


def test_torch_macro_f1_matches_sklearn():
    from common.methods import torch_macro_f1
    from common.metrics import compute_validation_macro_f1
    g = torch.Generator().manual_seed(3)
    for C in (2, 5, 8):
        logits = torch.randn(400, C, generator=g)
        y = torch.randint(0, C, (400,), generator=g)
        y[:50] = 0  # some classes may be absent from predictions
        assert abs(torch_macro_f1(logits, y, C) - compute_validation_macro_f1(logits, y, C)) < 1e-3


def test_early_stopping_respects_min_epochs():
    """Protocol v4: with an unchanging validation score, training must not stop before min_epochs."""
    from common.methods import fit
    lin = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(lin.parameters(), lr=0.0)
    t = {"val": torch.arange(4), "y": torch.tensor([0, 0, 1, 1]), "C": 2}
    x = torch.randn(4, 2)
    hp = {"epochs": 300, "patience": 5, "min_epochs": 40}
    out = fit({"m": lin}, opt, lambda e: None, lambda: lin(x), t, hp)
    assert out["epochs_run"] == 40 and out["best_epoch"] == 1
    out = fit({"m": lin}, opt, lambda e: None, lambda: lin(x), t, {**hp, "min_epochs": 0})
    assert out["epochs_run"] == 6
