#!/usr/bin/env python3
"""
E1 common-MLP comparison for CICIoT2023.

Methods:
  1. Full-Feature (39 features)
  2. Mutual Information (global top-20, training split only)
  3. Random Forest Importance (global top-20, training split only)
  4. DMSFA-FL (client/round-specific masks; mask-aware aggregation)

Important:
- Ten client CSVs are treated as partitions of global TRAIN only.
- Each client's rows are split locally into train/validation.
- Global validation is used for monitoring; global test is evaluated once at the end.
- The first three methods use sample-weighted FedAvg.
- DMSFA uses feature-column-aware aggregation for the first layer.
- TRIAL: DMSFA uses PDF 2 Eq. (6) absolute-risk-quality MI-prefix selection: cheap masked screening,
  then retrained candidate confirmation against the unchanged quality threshold.
  The accepted candidate update is reused as the actual FL client update.
- DMSFA's resource/risk inputs are deterministic simulated policy inputs.
- CPU/RAM/timings are host-process measurements; serialized bytes are estimates,
  not measured network traffic.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[4]  # repository root
WORK = ROOT / "Final_Experiments" / "Experiment_01_MLP"
CONFIG_PATH = WORK / "E1_IMPROVED_V1" / "configs" / "e1_eq18_trial.json"
DATA = ROOT / "data" / "processed"
OUT = WORK / "E1_IMPROVED_V1" / "results"
LOGS = WORK / "E1_IMPROVED_V1" / "logs"
DEVICE = None
FEATURES = None
NUM_CLASSES = None


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, n_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def sync_device():
    if DEVICE.type == "mps":
        torch.mps.synchronize()


class ProcessMonitor:
    """Samples host process-tree CPU and RSS while a run is active."""
    def __init__(self):
        self.proc = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.thread = None
        self.peak_rss = 0
        self.cpu_samples = []

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                procs = [self.proc] + self.proc.children(recursive=True)
                rss = 0
                for p in procs:
                    try:
                        rss += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self.peak_rss = max(self.peak_rss, rss)
                self.cpu_samples.append(self.proc.cpu_percent(interval=None))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self.stop_event.wait(0.20)

    def start(self):
        self.proc.cpu_percent(interval=None)
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        return {
            "sampled_process_tree_peak_rss_mb": self.peak_rss / (1024 ** 2),
            "mean_process_cpu_percent_samples": (
                float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0
            ),
            "max_process_cpu_percent_sample": (
                float(np.max(self.cpu_samples)) if self.cpu_samples else 0.0
            ),
        }


def load_data(seed: int, cfg: dict, include_test: bool = True):
    train = pd.read_csv(DATA / "splits" / "train.csv")
    val = pd.read_csv(DATA / "splits" / "validation.csv")
    test = pd.read_csv(DATA / "splits" / "test.csv") if include_test else None
    label_col = cfg["label_column"]
    features = [c for c in train.columns if c != label_col]

    frames_to_check = [("train", train), ("validation", val)]
    if include_test:
        frames_to_check.append(("test", test))
    for name, frame in frames_to_check:
        if frame.columns.tolist() != train.columns.tolist():
            raise ValueError(f"{name} columns/order differ from training CSV")
        if frame.isna().any().any():
            raise ValueError(f"{name} contains missing values")
        if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in features):
            raise ValueError(f"{name} contains non-numeric feature columns")

    # Normalize whitespace in labels consistently before encoding.
    for frame in ([train, val, test] if include_test else [train, val]):
        frame[label_col] = frame[label_col].astype(str).str.strip()

    le = LabelEncoder()
    y_train = le.fit_transform(train[label_col])
    unseen_labels = set(val[label_col])
    if include_test:
        unseen_labels |= set(test[label_col])
    unseen = unseen_labels - set(le.classes_)
    if unseen:
        raise ValueError(f"Validation/test contain unseen labels: {sorted(unseen)}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[features]).astype(np.float32)
    X_val = scaler.transform(val[features]).astype(np.float32)
    if include_test:
        X_test = scaler.transform(test[features]).astype(np.float32)
        y_test = le.transform(test[label_col]).astype(np.int64)
    else:
        X_test = np.empty((0, len(features)), dtype=np.float32)
        y_test = np.empty((0,), dtype=np.int64)
    y_val = le.transform(val[label_col]).astype(np.int64)

    # Verify client files collectively match global training data by row count.
    client_frames = []
    for cid in range(cfg["num_clients"]):
        p = DATA / "clients" / f"client_{cid:02d}.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        cdf = pd.read_csv(p)
        if cdf.columns.tolist() != train.columns.tolist():
            raise ValueError(f"Client {cid} columns/order mismatch")
        cdf[label_col] = cdf[label_col].astype(str).str.strip()
        client_frames.append(cdf)

    client_rows = sum(len(x) for x in client_frames)
    # Stronger integrity check: compare row-hash multisets, preserving duplicates.
    global_hashes = pd.util.hash_pandas_object(train, index=False).to_numpy()
    client_hashes = pd.util.hash_pandas_object(
        pd.concat(client_frames, ignore_index=True), index=False
    ).to_numpy()
    if not np.array_equal(np.sort(global_hashes), np.sort(client_hashes)):
        raise ValueError("Client CSV rows are not an exact multiset match to global train")
    if client_rows != len(train):
        raise ValueError(
            f"Client row total {client_rows} != global train rows {len(train)}. "
            "Stop: client partitions need an integrity audit."
        )

    rng = np.random.default_rng(seed)
    clients = []
    for cid, cdf in enumerate(client_frames):
        idx = np.arange(len(cdf))
        rng.shuffle(idx)
        cut = int(len(idx) * (1.0 - cfg["local_validation_fraction"]))
        tr_idx, va_idx = idx[:cut], idx[cut:]
        Xc = scaler.transform(cdf[features]).astype(np.float32)
        yc = le.transform(cdf[label_col]).astype(np.int64)
        clients.append({
            "X_train": Xc[tr_idx], "y_train": yc[tr_idx],
            "X_val": Xc[va_idx], "y_val": yc[va_idx],
        })

    return (features, le, X_train, y_train, X_val, y_val,
            X_test, y_test, clients)


def make_loader(X, y, batch_size, seed):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)


def apply_mask(X, mask):
    return X * mask.astype(np.float32)[None, :]


def train_local(global_state, X, y, mask, cfg, seed):
    model = MLP(len(FEATURES), cfg["hidden_units"], NUM_CLASSES).to(DEVICE)
    model.load_state_dict(global_state)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    Xm = apply_mask(X, mask)
    loader = make_loader(Xm, y, cfg["batch_size"], seed)
    model.train()
    for _ in range(cfg["local_epochs"]):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
    sync_device()
    return model.cpu().state_dict()


def fedavg(states, weights):
    total = float(sum(weights))
    result = {}
    for key in states[0]:
        result[key] = sum(
            states[i][key].float() * (weights[i] / total)
            for i in range(len(states))
        )
    return result


def mask_aware_aggregate(states, weights, masks, previous_state):
    """Sample-weight shared parameters; average fc1 columns only among selectors."""
    total = float(sum(weights))
    result = {}
    for key in ("fc1.bias", "fc2.weight", "fc2.bias"):
        result[key] = sum(
            states[i][key].float() * (weights[i] / total)
            for i in range(len(states))
        )
    cols = previous_state["fc1.weight"].float().clone()
    for j in range(len(FEATURES)):
        chosen = [i for i, m in enumerate(masks) if bool(m[j])]
        if chosen:
            denom = float(sum(weights[i] for i in chosen))
            cols[:, j] = sum(
                states[i]["fc1.weight"][:, j].float() *
                (weights[i] / denom) for i in chosen
            )
    result["fc1.weight"] = cols
    return result


def resource_schedule(cid, round_idx):
    patterns = [
        [0.90, 0.88, 0.86, 0.84, 0.82],
        [0.82, 0.76, 0.68, 0.60, 0.72],
        [0.70, 0.66, 0.55, 0.42, 0.58],
        [0.95, 0.92, 0.90, 0.88, 0.94],
        [0.60, 0.58, 0.52, 0.48, 0.62],
    ]
    base = patterns[cid % 5][round_idx % 5]
    offset = ((cid % 3) - 1) * 0.04
    return {
        "cpu": float(np.clip(base + offset, 0.1, 1.0)),
        "memory": float(np.clip(base - offset / 2, 0.1, 1.0)),
        "energy": float(np.clip(base - 0.03, 0.1, 1.0)),
        "bandwidth": float(np.clip(base + offset / 2, 0.1, 1.0)),
    }


def risk_schedule(cid, round_idx):
    base = [0.20, 0.35, 0.50, 0.65, 0.80][(cid + round_idx) % 5]
    if round_idx in (2, 3):
        base = min(1.0, base + 0.10)
    return float(base)


def estimate_feature_cost(feature_index, resources, cfg):
    """
    V1: Feature-specific base cost.
    Resource scarcity is represented through the capacity-based
    resource budget, not multiplied into every feature cost.
    """
    base_costs = cfg.get("feature_base_costs", {})
    feature = FEATURES[feature_index]
    base_cost = float(base_costs.get(feature, 1.0))
    return base_cost


def dmsfa_mask(cid, round_idx, mi_order, cfg, client, global_state, seed):
    """TRIAL: absolute risk-quality selector with resource feasibility checks.

    Stage 1 trains one full-feature local reference model and screens MI-prefix
    masks by applying each mask to that same trained model (inference only).
    Stage 2 retrains a small number of the smallest screening-qualified masks
    from the current global state. A reduced mask is accepted ONLY when this
    independently trained candidate meets the PDF 2 Eq. (6) quality target.

    The first candidate that passes confirmation is returned together with its
    trained local state, so the federated round can reuse that update rather
    than training it a second time. Failed confirmations are selector overhead.
    This is an approximate, bounded search over MI prefixes, not a global
    combinatorial minimum.
    """
    started = time.perf_counter()
    n_features = len(FEATURES)
    full_mask = np.ones(n_features, dtype=bool)

    resources = resource_schedule(cid, round_idx)
    risk = risk_schedule(cid, round_idx)
    weights = cfg["resource_weights"]
    capacity = sum(weights[k] * resources[k]
                   for k in ("cpu", "memory", "energy", "bandwidth"))

    qcfg = cfg["quality_policy"]
    # PDF 2, Eq. (6): absolute risk-dependent validation-F1 target.
    paper_quality_target = (
        float(qcfg["minimum"])
        + risk * (float(qcfg["maximum"]) - float(qcfg["minimum"]))
    )
    retention_fraction = None  # old diagnostic field, deliberately unused
    required_features = int(cfg["minimum_dmsfa_features"])
    max_features = min(int(cfg["maximum_dmsfa_features"]), n_features)
    costs = {j: estimate_feature_cost(j, resources, cfg) for j in range(n_features)}

    # Preserve the existing normalized resource-cost proxy and MI ordering.
    resource_limit = capacity * max_features
    prefix, cumulative_cost = [], 0.0
    for j in [int(x) for x in mi_order[:max_features]]:
        next_cost = cumulative_cost + costs[j]
        if next_cost > resource_limit:
            break
        prefix.append(j)
        cumulative_cost = next_cost

    def make_mask(indices):
        mask = np.zeros(n_features, dtype=bool)
        if len(indices):
            mask[np.asarray(indices, dtype=int)] = True
        return mask

    def score_state(state, mask):
        metrics = evaluate(state, client["X_val"], client["y_val"], mask, cfg)
        return float(metrics["macro_f1"])

    # Train the full-feature local reference once; it is validation-only.
    reference_started = time.perf_counter()
    full_reference_state = train_local(
        global_state, client["X_train"], client["y_train"],
        full_mask, cfg, seed
    )
    full_reference_quality = score_state(full_reference_state, full_mask)
    reference_training_seconds = time.perf_counter() - reference_started
    required_quality = float(paper_quality_target)

    if len(prefix) < required_features:
        proposed_mask = make_mask(prefix)
        policy = {
            **resources,
            "risk_input": float(risk),
            "full_reference_macro_f1": float(full_reference_quality),
            "target_retention_fraction": None,
            "required_quality": float(required_quality),
            "policy_capacity_score": float(capacity),
            "achieved_selection_macro_f1": 0.0,
            "quality_target_met": False,
            "selection_status": "resource_infeasible_skip_update",
            "proposed_feature_count": int(proposed_mask.sum()),
            "accepted_feature_count": 0,
            "fallback_used": True,
            "fallback_reason": "resource_infeasible",
            "estimated_feature_cost_proxy": float(cumulative_cost),
            "accepted_feature_cost_proxy": 0.0,
            "resource_budget_proxy": float(resource_limit),
            "resource_feasible": False,
            "quality_deficit": None,
            "skip_update": True,
            "candidate_evaluations": 0,
            "candidate_screening_evaluations": 0,
            "candidate_confirmation_trainings": 0,
            "reference_training_seconds": float(reference_training_seconds),
            "confirmation_training_seconds": 0.0,
            "selection_seconds": float(time.perf_counter() - started),
            "selector_version": "two_stage_screen_confirm_v2",
        }
        return None, policy, None

    # Screen candidate prefixes cheaply using the already-trained reference
    # model. The screen is only a filter; it can NEVER authorize acceptance.
    budget = int(cfg.get("candidate_evaluation_budget", 24))
    candidate_sizes = list(range(required_features, len(prefix) + 1))
    if len(candidate_sizes) > budget:
        positions = np.linspace(0, len(candidate_sizes) - 1, budget)
        chosen = sorted(set(int(round(x)) for x in positions))
        candidate_sizes = [candidate_sizes[i] for i in chosen]

    screened = []
    best_screen_quality = -1.0
    best_screen_mask = make_mask(prefix[:required_features])
    screening_started = time.perf_counter()
    for size in candidate_sizes:
        mask = make_mask(prefix[:size])
        quality = score_state(full_reference_state, mask)
        cost = float(sum(costs[j] for j in prefix[:size]))
        screened.append((size, quality, cost, mask))
        if quality > best_screen_quality:
            best_screen_quality = quality
            best_screen_mask = mask.copy()
    screening_seconds = time.perf_counter() - screening_started

    # Only masks that pass the inexpensive screen are eligible for confirmation.
    eligible = [item for item in screened if item[1] >= required_quality]
    eligible.sort(key=lambda item: item[0])
    confirm_budget = int(cfg.get("candidate_confirmation_budget", 3))

    confirmation_count = 0
    confirmation_seconds = 0.0
    failed_confirmation_seconds = 0.0
    best_confirmed_quality = -1.0
    best_confirmed_mask = None
    best_confirmed_cost = 0.0
    best_confirmed_state = None
    best_confirmed_train_seconds = 0.0
    accepted_mask = None
    accepted_state = None
    accepted_quality = None
    accepted_cost = None
    reused_training_seconds = 0.0

    for size, screen_quality, cost, mask in eligible[:confirm_budget]:
        tconfirm = time.perf_counter()
        candidate_state = train_local(
            global_state, client["X_train"], client["y_train"],
            mask, cfg, seed
        )
        actual_quality = score_state(candidate_state, mask)
        train_seconds = time.perf_counter() - tconfirm
        confirmation_count += 1
        confirmation_seconds += train_seconds
        if actual_quality > best_confirmed_quality:
            best_confirmed_quality = actual_quality
            best_confirmed_mask = mask.copy()
            best_confirmed_cost = cost
            best_confirmed_state = candidate_state
            best_confirmed_train_seconds = train_seconds
        if actual_quality >= required_quality:
            accepted_mask = mask.copy()
            accepted_state = candidate_state
            accepted_quality = actual_quality
            accepted_cost = cost
            reused_training_seconds = train_seconds
            break
        failed_confirmation_seconds += train_seconds

    if accepted_mask is not None:
        proposed_mask = accepted_mask.copy()
        final_mask = accepted_mask.copy()
        achieved_quality = float(accepted_quality)
        proposed_cost = float(accepted_cost)
        target_met = True
        status = "absolute_quality_target_met_confirmed"
        fallback_used = False
        fallback_reason = None
    else:
        # If the absolute quality requirement is not attained, Eq. (18)
        # has NO successful sufficient-mask solution found by this search.
        # Retain a budget-feasible mask and explicitly report its deficit;
        # NEVER substitute the resource-infeasible 39-feature mask.
        if best_confirmed_mask is not None:
            proposed_mask = best_confirmed_mask.copy()
            final_mask = best_confirmed_mask.copy()
            achieved_quality = float(best_confirmed_quality)
            proposed_cost = float(best_confirmed_cost)
            accepted_state = best_confirmed_state
            reused_training_seconds = float(best_confirmed_train_seconds)
            failed_confirmation_seconds = max(
                0.0, failed_confirmation_seconds - best_confirmed_train_seconds)
        else:
            proposed_mask = best_screen_mask.copy()
            final_mask = best_screen_mask.copy()
            proposed_cost = float(sum(
                costs[j] for j in np.flatnonzero(final_mask)))
            tconfirm = time.perf_counter()
            accepted_state = train_local(
                global_state, client["X_train"], client["y_train"],
                final_mask, cfg, seed)
            achieved_quality = float(score_state(accepted_state, final_mask))
            reused_training_seconds = time.perf_counter() - tconfirm
            confirmation_count += 1
            confirmation_seconds += reused_training_seconds
        target_met = bool(achieved_quality >= required_quality)
        status = ("absolute_quality_target_met_after_confirmation"
                  if target_met else "quality_deficient_resource_feasible")
        fallback_used = not target_met
        fallback_reason = None if target_met else "quality_target_not_met"

    accepted_feature_cost = float(sum(
        costs[j] for j in np.flatnonzero(final_mask)))
    if accepted_feature_cost > resource_limit + 1e-8:
        raise AssertionError("Selector produced an over-budget feature mask")

    # The accepted candidate's training is the actual local FL update and is
    # reused by the caller. Only reference training, screening, and failed
    # confirmations are charged to selector overhead.
    selector_overhead_seconds = (
        reference_training_seconds + screening_seconds + failed_confirmation_seconds
    )
    policy = {
        **resources,
        "risk_input": float(risk),
        "full_reference_macro_f1": float(full_reference_quality),
        "target_retention_fraction": None,
        "required_quality": float(required_quality),
        "policy_capacity_score": float(capacity),
        "achieved_selection_macro_f1": float(achieved_quality),
        "best_screening_macro_f1": float(best_screen_quality),
        "quality_target_met": bool(target_met),
        "selection_status": status,
        "proposed_feature_count": int(proposed_mask.sum()),
        "accepted_feature_count": int(final_mask.sum()),
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "estimated_feature_cost_proxy": float(proposed_cost),
        "accepted_feature_cost_proxy": accepted_feature_cost,
        "resource_budget_proxy": float(resource_limit),
        "resource_feasible": True,
        "quality_deficit": float(max(0.0, required_quality - achieved_quality)),
        "skip_update": False,
        "candidate_evaluations": int(len(screened)),
        "candidate_screening_evaluations": int(len(screened)),
        "candidate_confirmation_trainings": int(confirmation_count),
        "candidate_confirmation_budget": int(confirm_budget),
        "reference_training_seconds": float(reference_training_seconds),
        "screening_seconds": float(screening_seconds),
        "confirmation_training_seconds": float(confirmation_seconds),
        "reused_local_training_seconds": float(reused_training_seconds),
        "selection_seconds": float(selector_overhead_seconds),
        "selector_total_decision_seconds": float(time.perf_counter() - started),
        "selector_version": "two_stage_screen_confirm_v2",
    }
    return final_mask, policy, accepted_state


@torch.no_grad()
def evaluate(state, X, y, mask, cfg, batch_size=2048, labels=None):
    """
    Global validation/test callers pass all encoded labels.
    Client-local candidate metrics use the union of true and predicted labels,
    so classes predicted without validation support are penalized rather than
    silently omitted.
    """
    model = MLP(len(FEATURES), cfg["hidden_units"], NUM_CLASSES).to(DEVICE)
    model.load_state_dict(state)
    model.eval()

    Xm = apply_mask(X, mask)
    preds = []
    started = time.perf_counter()

    for batch_start in range(0, len(Xm), batch_size):
        xb = torch.from_numpy(
            Xm[batch_start:batch_start + batch_size]
        ).to(DEVICE)
        preds.append(model(xb).argmax(dim=1).cpu().numpy())

    sync_device()
    elapsed = time.perf_counter() - started
    pred = np.concatenate(preds)

    metric_labels = (
        np.asarray(labels, dtype=np.int64)
        if labels is not None
        else np.unique(np.concatenate((y, pred))).astype(np.int64)
    )

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision_score(
            y, pred, labels=metric_labels, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y, pred, labels=metric_labels, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y, pred, labels=metric_labels, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y, pred, average="weighted", zero_division=0
        )),
        # Standard balanced accuracy: mean recall over classes present in y_true.
        # Explicit labels avoid sklearn's warning when predictions contain a
        # class absent from this client's validation fold.
        "balanced_accuracy": float(recall_score(
            y, pred, labels=np.unique(y), average="macro", zero_division=0
        )),
        "metric_class_count": int(len(metric_labels)),
        "inference_total_seconds": float(elapsed),
        "inference_ms_per_sample": float(1000 * elapsed / len(y)),
        "predictions": pred,
    }


def serialized_size(state, mask=None):
    # Serialization estimate only; no network transmission is performed.
    payload = {"state_dict": state}
    if mask is not None:
        payload["feature_mask"] = np.flatnonzero(mask).astype(np.int16)
    buf = io.BytesIO()
    torch.save(payload, buf)
    return len(buf.getvalue())


def rank_features(X, y, seed, cfg):
    t0 = time.perf_counter()
    mi = mutual_info_classif(X, y, random_state=seed)
    mi_order = np.argsort(mi)[::-1]
    mi_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=100, random_state=seed, n_jobs=-1,
        class_weight="balanced_subsample", max_features="sqrt"
    )
    rf.fit(X, y)
    rf_order = np.argsort(rf.feature_importances_)[::-1]
    rf_seconds = time.perf_counter() - t0
    return mi_order, rf_order, mi_seconds, rf_seconds


def run_method(method, seed, data, cfg, mi_order, rf_order):
    (features, le, X_train, y_train, X_val, y_val,
     X_test, y_test, clients) = data
    global FEATURES, NUM_CLASSES
    FEATURES = features
    NUM_CLASSES = len(le.classes_)
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    if method == "Full-Feature":
        fixed = np.ones(len(features), dtype=bool)
    elif method == "Mutual Information":
        fixed = np.zeros(len(features), dtype=bool)
        fixed[mi_order[:cfg["baseline_feature_budget"]]] = True
    elif method == "Random Forest Importance":
        fixed = np.zeros(len(features), dtype=bool)
        fixed[rf_order[:cfg["baseline_feature_budget"]]] = True
    else:
        fixed = None

    model = MLP(len(features), cfg["hidden_units"], NUM_CLASSES).to(DEVICE)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del model
    round_rows, client_rows = [], []
    total_train = total_agg = total_select = 0.0
    total_payload = 0
    last_masks = [None] * cfg["num_clients"]
    final_masks = []
    final_proposed_feature_counts = []
    final_fallback_count = 0

    for rnd in range(cfg["federated_rounds"]):
        states, weights, masks = [], [], []
        proposed_feature_counts = []
        fallback_count = 0
        selection_round = training_round = aggregation_round = 0.0
        for cid, client in enumerate(clients):
            tsel = time.perf_counter()
            if fixed is not None:
                mask = fixed.copy()
                policy = {}
            else:
                mask, policy, precomputed_state = dmsfa_mask(
                    cid=cid,
                    round_idx=rnd,
                    mi_order=mi_order,
                    cfg=cfg,
                    client=client,
                    global_state=global_state,
                    seed=seed * 100000 + rnd * 100 + cid,
                )
            proposed_count = policy.get('proposed_feature_count', int(mask.sum()))
            fallback_used = bool(policy.get('fallback_used', False))
            proposed_feature_counts.append(int(proposed_count))
            fallback_count += int(fallback_used)
            if mask is None:
                # No resource/cardinality-feasible mask: do not submit an
                # invalid client model update to the federated server.
                client_rows.append({
                    "seed": seed, "method": method, "round": rnd + 1,
                    "client": cid, "selected_features": 0,
                    "accepted_features": 0, "skipped_update": True,
                    **policy,
                })
                continue
            if fixed is not None:
                precomputed_state = None
            # Selector-reported overhead excludes an accepted candidate update
            # that is reused as the actual local FL training result.
            select_s = (
                float(policy.get("selection_seconds", time.perf_counter() - tsel))
                if fixed is None else 0.0
            )
            selection_round += select_s

            if precomputed_state is not None:
                state = precomputed_state
                train_s = float(policy.get("reused_local_training_seconds", 0.0))
            else:
                ttrain = time.perf_counter()
                state = train_local(
                    global_state, client["X_train"], client["y_train"], mask,
                    cfg, seed * 100000 + rnd * 100 + cid
                )
                sync_device()
                train_s = time.perf_counter() - ttrain
            training_round += train_s

            states.append(state)
            weights.append(len(client["y_train"]))
            masks.append(mask)
            total_payload += serialized_size(state, mask if method == "DMSFA-FL" else None)
            changed = (
                int(np.sum(mask != last_masks[cid]))
                if last_masks[cid] is not None else int(mask.sum())
            )
            last_masks[cid] = mask.copy()
            client_rows.append({
                "seed": seed, "method": method, "round": rnd + 1,
                "client": cid, "selected_features": int(mask.sum()),
                "proposed_features": policy.get("proposed_feature_count"),
                "accepted_features": int(mask.sum()),
                "fallback_used": policy.get("fallback_used"),
                "fallback_reason": policy.get("fallback_reason"),
                "accepted_feature_cost_proxy": policy.get(
                    "accepted_feature_cost_proxy"
                ),
                "mask_changes": changed, "selection_seconds": select_s,
                "local_training_seconds": train_s,
                "full_reference_macro_f1": policy.get("full_reference_macro_f1"),
                "target_retention_fraction": policy.get("target_retention_fraction"),
                "required_quality": policy.get("required_quality"),
                "achieved_selection_macro_f1": policy.get(
                    "achieved_selection_macro_f1"
                ),
                "quality_target_met": policy.get("quality_target_met"),
                "selection_status": policy.get("selection_status"),
                "estimated_feature_cost_proxy": policy.get(
                    "estimated_feature_cost_proxy"
                ),
                "candidate_evaluations": policy.get("candidate_evaluations"),
                **policy,
            })

        if not states:
            raise RuntimeError(
                "No feasible client update in this round. "
                "The previous global state should be retained and the "
                "infeasibility reported; refusing to create invalid outputs.")
        tagg = time.perf_counter()
        if method == "DMSFA-FL":
            global_state = mask_aware_aggregate(states, weights, masks, global_state)
        else:
            global_state = fedavg(states, weights)
        sync_device()
        agg_s = time.perf_counter() - tagg
        aggregation_round += agg_s

        union = np.any(np.stack(masks), axis=0)
        val_metrics = evaluate(
            global_state, X_val, y_val, union, cfg,
            labels=np.arange(NUM_CLASSES)
        )
        round_rows.append({
            "seed": seed, "method": method, "round": rnd + 1,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "mean_client_features": float(np.mean([m.sum() for m in masks])),
            "union_features": int(union.sum()),
            "mean_proposed_client_features": float(np.mean(proposed_feature_counts)),
            "fallback_clients": int(fallback_count),
            "selection_seconds": selection_round,
            "training_seconds": training_round,
            "aggregation_seconds": aggregation_round,
        })
        total_select += selection_round
        total_train += training_round
        total_agg += aggregation_round
        final_masks = masks
        final_proposed_feature_counts = proposed_feature_counts
        final_fallback_count = fallback_count

    final_union = np.any(np.stack(final_masks), axis=0)
    test_metrics = evaluate(
        global_state, X_test, y_test, final_union, cfg,
        labels=np.arange(NUM_CLASSES)
    )
    y_pred = test_metrics.pop("predictions")
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(NUM_CLASSES))
    per_class_f1 = f1_score(y_test, y_pred, average=None,
                            labels=np.arange(NUM_CLASSES), zero_division=0)
    per_class = pd.DataFrame({
        "class_id": np.arange(NUM_CLASSES),
        "class_label": le.classes_,
        "f1": per_class_f1,
        "support": np.bincount(y_test, minlength=NUM_CLASSES),
    })
    summary = {
        "seed": seed, "method": method, "device": str(DEVICE),
        "num_classes": NUM_CLASSES, "total_features": len(features),
        "mean_client_features": float(np.mean([m.sum() for m in final_masks])),
        "union_features": int(final_union.sum()),
        "mean_proposed_client_features": float(np.mean(final_proposed_feature_counts)),
        "final_round_fallback_clients": int(final_fallback_count),
        "final_round_fallback_rate_percent": float(100 * final_fallback_count / len(clients)),
        "mean_client_feature_reduction_percent": float(
            100 * (1 - np.mean([m.sum() for m in final_masks]) / len(features))
        ),
        "feature_reduction_vs_39_percent": float(
            100 * (1 - final_union.sum() / len(features))
        ),
        "total_local_training_seconds": total_train,
        "total_feature_selection_seconds": total_select,
        "total_aggregation_seconds": total_agg,
        "serialized_update_payload_estimate_bytes": int(total_payload),
        **{k: v for k, v in test_metrics.items() if k != "predictions"},
    }
    return summary, round_rows, client_rows, cm, per_class


def run_selector_diagnostic(seed, cfg):
    """One client-round selector smoke test; test.csv is not loaded."""
    global FEATURES, NUM_CLASSES, DEVICE
    seed_everything(seed)
    data = load_data(seed, cfg, include_test=False)
    features, le, X_train, y_train, X_val, y_val, _, _, clients = data
    FEATURES = features
    NUM_CLASSES = len(le.classes_)

    mi_scores = mutual_info_classif(X_train, y_train, random_state=seed)
    mi_order = np.argsort(mi_scores)[::-1]

    model = MLP(len(features), cfg["hidden_units"], NUM_CLASSES).to(DEVICE)
    global_state = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    del model

    # One representative client and round keeps the diagnostic inexpensive.
    mask, policy, _ = dmsfa_mask(
        cid=0,
        round_idx=0,
        mi_order=mi_order,
        cfg=cfg,
        client=clients[0],
        global_state=global_state,
        seed=seed * 100000,
    )
    row = {
        "seed": seed,
        "client": 0,
        "round": 1,
        "accepted_features": int(mask.sum()),
        **policy,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "e1_selector_diagnostic_optimized.csv"
    pd.DataFrame([row]).to_csv(path, index=False)

    print("\n===== SELECTOR DIAGNOSTIC (NO TEST DATA LOADED) =====")
    print(f"Full-reference local validation Macro-F1: {policy.get('full_reference_macro_f1', 0):.5f}")
    print("Quality policy: absolute risk-dependent Macro-F1")
    print(f"Selection status: {policy.get('selection_status', 'unknown')}")
    print(f"Quality target met: {policy.get('quality_target_met', False)}")
    print(f"Required local Macro-F1: {policy.get('required_quality', 0):.5f}")
    print(f"Achieved candidate Macro-F1: {policy.get('achieved_selection_macro_f1', 0):.5f}")
    print(f"Proposed features: {policy.get('proposed_feature_count', 0)}")
    print(f"Accepted features: {mask.sum()} / {len(features)}")
    print(f"Fallback used: {policy.get('fallback_used')}")
    print(f"Candidate screening evaluations: {policy.get('candidate_screening_evaluations')}")
    print(f"Candidate confirmation trainings: {policy.get('candidate_confirmation_trainings')}")
    print(f"Selection overhead: {policy.get('selection_seconds', 0):.2f}s")
    print(f"Selector decision time: {policy.get('selector_total_decision_seconds', 0):.2f}s")
    print(f"Saved: {path}")
    print("TEST CSV WAS NOT OPENED OR EVALUATED.")


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--selector-diagnostic", action="store_true",
                        help="Run one client-round selector check without loading test.csv")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text())
    global OUT, LOGS
    output_subdir = cfg.get("output_subdir", "optimized_selector_v2")
    OUT = WORK / "E1_IMPROVED_V1" / "results" / output_subdir
    LOGS = WORK / "E1_IMPROVED_V1" / "logs" / output_subdir
    if torch.backends.mps.is_available() and cfg.get("torch_device") == "mps":
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")
    torch.set_num_threads(int(cfg.get("torch_num_threads", 2)))

    if args.selector_diagnostic:
        run_selector_diagnostic(args.seed, cfg)
        return

    seeds = cfg["seeds"] if args.all_seeds else [args.seed]
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    all_summary, all_rounds, all_clients = [], [], []
    monitor = ProcessMonitor()
    monitor.start()
    run_start = time.perf_counter()

    for seed in seeds:
        print(f"\n===== E1 seed {seed} | device={DEVICE} =====", flush=True)
        seed_everything(seed)
        data = load_data(seed, cfg)
        features, le, Xtr, ytr = data[0], data[1], data[2], data[3]
        mi_order, rf_order, mi_t, rf_t = rank_features(Xtr, ytr, seed, cfg)
        pd.DataFrame({
            "feature": features,
            "mi_rank": np.argsort(np.argsort(-np.array(
                mutual_info_classif(Xtr, ytr, random_state=seed)
            ))) + 1,
        }).to_csv(OUT / f"feature_ranking_mi_seed{seed}.csv", index=False)

        for method in cfg["methods"]:
            print(f"Running {method}...", flush=True)
            seed_everything(seed)  # same initialization seed for each method
            summary, rounds, clients, cm, per_class = run_method(
                method, seed, data, cfg, mi_order, rf_order
            )
            summary["mi_ranking_seconds"] = mi_t
            summary["rf_ranking_seconds"] = rf_t
            all_summary.append(summary)
            all_rounds.extend(rounds)
            all_clients.extend(clients)
            safe = method.lower().replace(" ", "_").replace("-", "_")
            pd.DataFrame(cm).to_csv(
                OUT / f"confusion_{safe}_seed{seed}.csv", index=False
            )
            per_class.to_csv(
                OUT / f"per_class_{safe}_seed{seed}.csv", index=False
            )
            print(
                f"  test Macro-F1={summary['macro_f1']:.5f}; "
                f"features(mean clients/union)="
                f"{summary['mean_client_features']:.1f}/"
                f"{summary['union_features']}; "
                f"proposed_mean={summary['mean_proposed_client_features']:.1f}; "
                f"fallbacks={summary['final_round_fallback_clients']}/"
                f"{cfg['num_clients']}; "
                f"train={summary['total_local_training_seconds']:.1f}s",
                flush=True
            )

    runtime = time.perf_counter() - run_start
    monitor_stats = monitor.stop()
    pd.DataFrame(all_summary).to_csv(OUT / "e1_method_summary.csv", index=False)
    pd.DataFrame(all_rounds).to_csv(OUT / "e1_round_metrics.csv", index=False)
    pd.DataFrame(all_clients).to_csv(OUT / "e1_client_metrics.csv", index=False)
    run_info = {
        "seeds_run": seeds, "device": str(DEVICE),
        "wall_clock_seconds": runtime,
        "monitoring": monitor_stats,
        "selector_version": "two_stage_screen_confirm_v2",
        "selector_description": (
            "One full-feature local reference model; MI-prefix screening by masked "
            "inference; up to three smallest screen-qualified prefixes are retrained "
            "and test the PDF 2 Eq. (6) absolute quality target. "
            "Accepted candidate update is reused for the FL round."
        ),
        "data_protocol": {
            "train_rows": 201007, "validation_rows": 43073, "test_rows": 43074,
            "client_rows_are_partitioned_from_global_train": True,
            "local_validation_fraction": cfg["local_validation_fraction"],
            "test_used_only_after_federated_training": True,
        },
        "caveats": [
            "Client partitions are virtual clients, not physical IoT devices.",
            "Resource and risk values are deterministic simulated controller inputs.",
            "DMSFA feature cost is a heuristic proxy, not a physical resource measurement.",
            "Full-reference and candidate model training add computation; all such work is included in feature-selection time.",
            "Process-tree RSS is sampled and may double-count shared memory.",
            "CPU samples are host process measurements; no MPS GPU utilization is reported.",
            "Serialized update sizes are estimates, not actual network traffic.",
            "Five seeds share one fixed train/validation/test split; seed variation is not independent test-set variation.",
            "DMSFA global test inference uses the union of final client masks; report mean client mask size and union size separately.",
            "Global validation/test macro precision, recall and F1 use the complete encoded class list.",
            "Client-local candidate-selection macro-F1 uses the union of true and predicted classes; predicted-only classes receive zero F1.",
            "DMSFA selection is greedy and approximate; it does not prove a globally minimum sufficient feature count.",
            "PDF 2 Eq. (6): absolute quality target = F_min + risk*(F_max-F_min); failed masks are reported as quality-deficient or resource-infeasible, never counted as sufficient.",
            "DMSFA uses a bounded, deterministic MI-ranked nested-prefix scan; it is approximate and does not prove a globally minimum subset over all feature combinations.",
            "The selector's full-feature reference and candidate quality are local validation metrics; the held-out test set is not used for selection.",
            "Proposed and accepted feature counts are logged separately; a quality-deficient feasible mask never implies the quality target is met.",
            "The first three methods use sample-weighted FedAvg; DMSFA uses mask-aware sample-weighted parameter aggregation, so aggregation rule is a comparison difference.",
        ],
    }
    (LOGS / "e1_run_metadata.json").write_text(json.dumps(run_info, indent=2))
    print("\n===== RUN COMPLETE =====")
    print("Summary:", OUT / "e1_method_summary.csv")
    print("Round metrics:", OUT / "e1_round_metrics.csv")
    print("Client metrics:", OUT / "e1_client_metrics.csv")
    print("Metadata:", LOGS / "e1_run_metadata.json")
    print("Host monitoring:", monitor_stats)


if __name__ == "__main__":
    main()
