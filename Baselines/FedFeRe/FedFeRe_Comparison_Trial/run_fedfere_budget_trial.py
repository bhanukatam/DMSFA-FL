#!/usr/bin/env python3
"""EXPLORATORY CICIoT2023 Fed-FeRe-style FL baseline; VALIDATION ONLY.

Paper basis: Nguyen et al. (2026), Fed-FeRe, Algorithm 2, Eq. (9).
This is an explicitly adapted, transparent reproduction, NOT a claim that the
original authors' code, their original dataset, or exact temporal GRU input
semantics have been reproduced.

Only the TRAIN and VALIDATION data are loaded. No held-out test data is read.
E1 official four methods stay unchanged. This run is a separate supplementary
baseline for the requested DMSFA-FL vs Fed-FeRe comparison.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import chi2
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path.cwd()
TRIAL = (PROJECT / "Final_Experiments" / "Experiment_01_MLP" /
         "E1_IMPROVED_V1" / "src" / "run_e1_eq18_trial.py")
TRIAL_CONFIG = (PROJECT / "Final_Experiments" / "Experiment_01_MLP" /
                "E1_IMPROVED_V1" / "configs" / "e1_eq18_trial.json")
HISTORICAL = (PROJECT / "Final_Experiments" / "Experiment_01_MLP" /
              "E1_IMPROVED_V1" / "results" / "e1_improved_v1" /
              "e1_round_metrics.csv")


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def normalized_local_chi2(X, y):
    """Fit no label-dependent preprocessing; all scaling computed on local train.

    Chi2 requires nonnegative features. Zero-variance features get score zero.
    Normalize to [0,1] *per client* so server can compare client score vectors;
    this normalization is an adaptation, not an author-verified implementation.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("Expected a nonempty local training matrix")
    lo = X.min(axis=0)
    span = X.max(axis=0) - lo
    scaled = np.divide(X - lo, span, out=np.zeros_like(X), where=span > 0)
    scaled = np.clip(scaled, 0, 1)
    if len(np.unique(y)) < 2:
        return np.zeros(X.shape[1], dtype=np.float64)
    values, _ = chi2(scaled, y)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(0, values)
    top = float(values.max())
    return values / top if top > 0 else values


def aggregate_client_scores(clients):
    scores = []
    weights = []
    for client in clients:
        y = client["y_train"]
        scores.append(normalized_local_chi2(client["X_train"], y))
        weights.append(len(y))
    return np.average(np.stack(scores), axis=0, weights=weights), scores, weights


def threshold_mask(scores, theta, min_features=1):
    scores = np.asarray(scores, dtype=float)
    mask = scores >= float(theta)
    if int(mask.sum()) < int(min_features):
        order = np.argsort(-scores, kind="stable")
        mask[order[:min_features]] = True
    return mask.astype(bool)


def next_theta(theta, previous_accuracy, alpha, eta):
    """Paper Eq. (9) + the direction described in Sec. 4.

    prev_acc < alpha => decrease threshold to admit more features.
    prev_acc > alpha => increase threshold to discard features.
    """
    d = float(eta) * abs(float(previous_accuracy) - float(theta))
    direction = -1 if previous_accuracy < alpha else (1 if previous_accuracy > alpha else 0)
    return float(np.clip(theta + direction * d, 0.0, 1.0))


class SnapshotGRU(nn.Module):
    """GRU with one traffic-record time step; NOT temporal sequence modeling.

    Paper specifies 2-layer/256 GRU with an input feature vector. This uses the
    same layers but current CICIoT2023 CSVs do not provide ordered sequences.
    """
    def __init__(self, d, classes, hidden=256, layers=2):
        super().__init__()
        self.rnn = nn.GRU(d, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        sequence = x.unsqueeze(1)   # [samples, single_time_step, features]
        _, hidden = self.rnn(sequence)
        return self.head(hidden[-1])


def make_model(m, backbone, d, classes, cfg, hidden, layers):
    if backbone == "mlp":
        return m.MLP(d, cfg["hidden_units"], classes)
    return SnapshotGRU(d, classes, hidden, layers)


def train_local_gru(global_state, X, y, mask, cfg, seed, m, d, classes, hidden, layers):
    model = SnapshotGRU(d, classes, hidden, layers).to(m.DEVICE)
    model.load_state_dict(global_state)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.from_numpy((X * mask).astype(np.float32)),
                       torch.from_numpy(y.astype(np.int64)))
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    model.train()
    for _ in range(cfg["local_epochs"]):
        for xb, yb in loader:
            xb, yb = xb.to(m.DEVICE), yb.to(m.DEVICE)
            opt.zero_grad()
            loss(model(xb), yb).backward()
            opt.step()
    if m.DEVICE.type == "mps":
        torch.mps.synchronize()
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


@torch.no_grad()
def evaluate_gru(state, X, y, mask, m, d, classes, hidden, layers):
    model = SnapshotGRU(d, classes, hidden, layers).to(m.DEVICE)
    model.load_state_dict(state)
    model.eval()
    preds = []
    start = time.perf_counter()
    for j in range(0, len(y), 2048):
        x = torch.from_numpy((X[j:j+2048] * mask).astype(np.float32)).to(m.DEVICE)
        preds.append(model(x).argmax(1).cpu().numpy())
    if m.DEVICE.type == "mps":
        torch.mps.synchronize()
    p = np.concatenate(preds)
    return dict(accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y,p,labels=np.arange(classes),average="macro",zero_division=0)),
                macro_precision=float(precision_score(y,p,labels=np.arange(classes),average="macro",zero_division=0)),
                macro_recall=float(recall_score(y,p,labels=np.arange(classes),average="macro",zero_division=0)),
                weighted_f1=float(f1_score(y,p,average="weighted",zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y,p)),
                inference_total_seconds=float(time.perf_counter()-start))


def resolve_alpha(args):
    """Use pre-existing round-1 full-feature validation accuracy or explicit α.

    If supplied via --alpha, it is the *already adjusted* target (base + margin).
    """
    if args.alpha is not None:
        if not 0 <= args.alpha <= 1:
            raise ValueError("--alpha must be in [0,1]")
        return float(args.alpha), {"source":"user_supplied", "alpha":args.alpha}
    if args.backbone != "mlp":
        raise ValueError("For GRU, supply --alpha explicitly from a GRU warm-up or matching baseline. Never use the MLP alpha.")
    if not HISTORICAL.exists():
        raise FileNotFoundError(f"Missing historical reference {HISTORICAL}; supply --alpha explicitly")
    d = pd.read_csv(HISTORICAL)
    hit = d[(d.seed == args.seed) & (d["round"] == 1) & (d.method == "Full-Feature")]
    if len(hit) != 1:
        raise ValueError("Missing or duplicate round-1 full-feature historical row for seed")
    base = float(hit.iloc[0].validation_accuracy)
    alpha = min(1.0, base + args.kappa)
    return alpha, {"source":"historical_E1_round1_fullfeature_validation_accuracy", "baseline_accuracy":base,
                   "margin_kappa":args.kappa, "alpha":alpha,
                   "warning":"historical run used to set target; separate from current paired 10-round DMSFA validation run"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--rounds",type=int,default=10)
    ap.add_argument("--epochs",type=int,default=3)
    ap.add_argument("--backbone",choices=("mlp","gru"),default="mlp")
    ap.add_argument("--alpha",type=float,default=None,
                    help="explicit Fed-FeRe accuracy target α; default MLP historical round-1 Full-Feature accuracy + κ")
    ap.add_argument("--kappa",type=float,default=0.007,
                    help="accuracy margin used only for historical alpha; paper example uses κ=0.7 percentage points")
    ap.add_argument("--threshold-quantile",type=float,default=0.70)
    ap.add_argument("--threshold-eta",type=float,default=0.001)
    ap.add_argument("--min-features",type=int,default=1)
    ap.add_argument("--gru-hidden",type=int,default=256)
    ap.add_argument("--gru-layers",type=int,default=2)
    args = ap.parse_args()
    if not (1 <= args.rounds <= 10000 and 1 <= args.epochs <= 1000):
        ap.error("--rounds and --epochs must be positive")
    if not (0 <= args.threshold_quantile <= 1 and args.threshold_eta >= 0):
        ap.error("Threshold quantile must be [0,1] and eta nonnegative")
    if not (TRIAL.exists() and TRIAL_CONFIG.exists()):
        ap.error("Missing E1 Eq18 trial files in project root; extract DMSFA_E1_Phase1_Fix.zip first")
    alpha, alpha_details = resolve_alpha(args)
    spec=importlib.util.spec_from_file_location("e1_trial_for_baseline", TRIAL)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg=json.loads(TRIAL_CONFIG.read_text())
    cfg["federated_rounds"]=args.rounds
    cfg["local_epochs"]=args.epochs
    m.DEVICE=(torch.device("mps") if cfg.get("torch_device")=="mps" and torch.backends.mps.is_available()
              else torch.device("cpu"))
    torch.set_num_threads(int(cfg.get("torch_num_threads",2)))

    # ID will not collide with official E1 outputs. Never overwrite prior runs.
    ident=(f"fedfere_chi2_{args.backbone}_{args.rounds}r_{args.epochs}e_"
           f"seed{args.seed}_eta{args.threshold_eta:g}_q{args.threshold_quantile:g}_min{args.min_features}")
    output=PROJECT / "Final_Experiments" / "Experiment_01_MLP" / "Supplemental_FedFeRe" / ident
    if output.exists():
        ap.error(f"Output already exists; refusing to overwrite: {output}")
    print("VALIDATION-ONLY BASE PAPER ADAPTATION; HELD-OUT TEST CSV WILL NOT BE LOADED",flush=True)
    print(f"seed={args.seed}, rounds={args.rounds}, epochs={args.epochs}, backbone={args.backbone}, device={m.DEVICE}",flush=True)
    seed_all(args.seed)
    features, le, Xtr,ytr,Xval,yval,Xtest,ytest,clients=m.load_data(args.seed,cfg,include_test=False)
    if len(Xtest)!=0 or len(ytest)!=0: raise AssertionError("Test dataset loaded unexpectedly")
    m.FEATURES=features
    m.NUM_CLASSES=len(le.classes_)
    d=len(features)
    if args.min_features < 1 or args.min_features>d: ap.error("--min-features outside feature universe")
    tchi=time.perf_counter()
    importance, local_scores, weights=aggregate_client_scores(clients)
    selection_time=time.perf_counter()-tchi
    theta=float(np.quantile(importance,args.threshold_quantile))
    print(f"Aggregated local training-only chi2 scores: initial theta={theta:.6f}, alpha={alpha:.6f}")
    seed_all(args.seed)
    model=make_model(m,args.backbone,d,len(le.classes_),cfg,args.gru_hidden,args.gru_layers).to(m.DEVICE)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    del model
    output.mkdir(parents=True)
    rows=[]; mask_rows=[]
    prior_accuracy=None
    start=time.perf_counter()
    for rnd in range(1,args.rounds+1):
        if prior_accuracy is not None:
            theta=next_theta(theta,prior_accuracy,alpha,args.threshold_eta)
        mask=threshold_mask(importance,theta,args.min_features)
        states=[]; weights=[]
        ttrain=time.perf_counter()
        for cid,client in enumerate(clients):
            s=args.seed*100000+(rnd-1)*100+cid
            if args.backbone=="mlp":
                new=m.train_local(state,client["X_train"],client["y_train"],mask,cfg,s)
            else:
                new=train_local_gru(state,client["X_train"],client["y_train"],mask,cfg,s,m,d,
                                    len(le.classes_),args.gru_hidden,args.gru_layers)
            states.append(new)
            weights.append(len(client["y_train"]))
        local_seconds=time.perf_counter()-ttrain
        tagg=time.perf_counter()
        state=m.fedavg(states,weights) # common mask, compatible parameter shapes
        aggregation_seconds=time.perf_counter()-tagg
        if args.backbone=="mlp":
            metrics=m.evaluate(state,Xval,yval,mask,cfg,labels=np.arange(len(le.classes_)))
        else:
            metrics=evaluate_gru(state,Xval,yval,mask,m,d,len(le.classes_),args.gru_hidden,args.gru_layers)
        prior_accuracy=metrics["accuracy"] # paper threshold policy monitors accuracy, not Macro-F1
        serialized_up_bytes=sum(m.serialized_size(s) for s in states)
        serialized_down_bytes=len(clients)*m.serialized_size(state)
        row={"round":rnd,"seed":args.seed,"method":"Fed-FeRe-style chi2 adaptive threshold",
             "backbone":args.backbone,"validation_accuracy":metrics["accuracy"],
             "validation_macro_f1":metrics["macro_f1"],
             "validation_macro_precision":metrics["macro_precision"],
             "validation_macro_recall":metrics["macro_recall"],
             "validation_weighted_f1":metrics["weighted_f1"],
             "validation_balanced_accuracy":metrics["balanced_accuracy"],
             "selected_features":int(mask.sum()),"theta":theta,"alpha":alpha,
             "chi2_initial_selection_seconds":selection_time if rnd==1 else 0,
             "training_seconds":local_seconds,"aggregation_seconds":aggregation_seconds,
             "inference_seconds":metrics["inference_total_seconds"],
             "serialized_uplink_bytes_estimate":serialized_up_bytes,
             "serialized_downlink_bytes_estimate":serialized_down_bytes}
        rows.append(row)
        mask_rows.append({"round":rnd,"theta":theta,"selected_features":int(mask.sum()),
                          "selected_feature_names":json.dumps([features[i] for i in np.flatnonzero(mask)]),
                          "binary_mask":json.dumps([int(x) for x in mask])})
        print(f"round {rnd:2d}/{args.rounds} | validation Macro-F1={metrics['macro_f1']:.5f} "
              f"| accuracy={metrics['accuracy']:.5f} | features={int(mask.sum())}/{d} | theta={theta:.5f}",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(output/"validation_round_metrics.csv",index=False)
    pd.DataFrame(mask_rows).to_csv(output/"mask_history.csv",index=False)
    pd.DataFrame({"feature":features,"aggregate_normalized_chi2":importance}).sort_values(
        "aggregate_normalized_chi2",ascending=False).to_csv(output/"feature_ranking.csv",index=False)
    total_runtime=time.perf_counter()-start
    metadata={"status":"EXPLORATORY VALIDATION ONLY; NOT PAPER-FAITHFUL REPRODUCTION",
              "paper":"Nguyen et al., Fed-FeRe, Cybersecurity (2026), Algorithm 2 / Eq. (9)",
              "dataset":"CICIoT2023, 39 features, 34 target labels, 10 virtual clients (from existing project)",
              "source_data":"existing project train/validation/client CSVs; test.csv NOT loaded",
              "seed":args.seed,"rounds":args.rounds,"local_epochs":args.epochs,"batch_size":cfg["batch_size"],
              "learning_rate":cfg["learning_rate"],"backbone":args.backbone,
              "gru_hidden":args.gru_hidden if args.backbone=="gru" else None,
              "gru_layers":args.gru_layers if args.backbone=="gru" else None,
              "device":str(m.DEVICE),"theta_init_quantile":args.threshold_quantile,
              "theta_eta":args.threshold_eta,"alpha_details":alpha_details,
              "chi2_calculation":"client-local min-max scaled training features; scores normalized by each client's max; sample-weighted score aggregation",
              "threshold_rule":"Eq(9) eta * |previous validation accuracy - previous theta|, clip [0,1]; lower below alpha, higher above alpha",
              "min_feature_nonempty_guard":args.min_features,
              "mask_aggregation":"common global feature mask shared by all clients each round, sample-weighted FedAvg of same-shape parameters",
              "training_runtime_seconds":total_runtime,"chi2_initial_selection_seconds":selection_time,
              "original_paper_differences":[
                "Original uses CIC-TON-IoT and 5 clients; here CICIoT2023 and 10 existing clients",
                "Reference reports 400 FL rounds and local epoch 1; here configurable and default 10 rounds / 3 epochs to match exploratory E1",
                "We normalize chi2 local scores and aggregate by sample counts; precise authors' weighting and initialization not fully specified",
                "Paper ambiguous about rank sign (mentions smaller chi2 importance); we use statistically conventional larger=more relevant",
                "The original paper describes dynamic theta and alpha; this adapts alpha from historical reference or user input",
                "Common MLP arm is not paper GRU; intended for same-backbone controlled comparison",
                "GRU arm uses one-step traffic snapshots, so sequential/temporal modeling equivalence has not been established",
                "Simulated serialized bytes are not measured network traffic",
                "No privacy guarantees from local score transfer unless secure aggregation is implemented"]}
    (output/"run_manifest.json").write_text(json.dumps(metadata,indent=2))
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4.5))
        ax.plot(df["round"],df["validation_macro_f1"],marker="o",label=f"Fed-FeRe-style ({args.backbone})")
        ax.set(xlabel="Federated round",ylabel="Global validation Macro-F1",
               title="Fed-FeRe-style exploratory baseline - validation only")
        ax.grid(alpha=.2);ax.legend();fig.tight_layout()
        fig.savefig(output/"validation_macro_f1_vs_round.png",dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    # Optional *direct paired* comparison only when same backbone & budget exists.
    prior=(PROJECT/"Final_Experiments"/"Experiment_01_MLP"/"E1_IMPROVED_V1"/"results"/
           f"e1_validation_only_{args.rounds}r_{args.epochs}e_seed{args.seed}"/"validation_summary.csv")
    if args.backbone=="mlp" and prior.exists():
        prior_df=pd.read_csv(prior)
        dms=prior_df.loc[prior_df.method=="DMSFA-FL"]
        if len(dms)==1:
            dms_score=float(dms.iloc[0]["validation_macro_f1"])
            base_score=float(df.iloc[-1]["validation_macro_f1"])
            rel=(dms_score/base_score-1)*100 if base_score>0 else float("nan")
            comp=pd.DataFrame([
                {"method":"DMSFA-FL", "global_validation_macro_f1":dms_score},
                {"method":"Fed-FeRe-style chi2 + common MLP", "global_validation_macro_f1":base_score}
            ])
            comp.to_csv(output/"paired_validation_comparison.csv",index=False)
            (output/"comparison_readme.txt").write_text(
                f"Paired single-seed exploratory common-MLP comparison. DMSFA={dms_score:.6f}; "
                f"FedFeReStyle={base_score:.6f}; relative delta={rel:.2f}%. "
                "NOT full base-paper reproduction or final scientific claim.\n")
            print(f"Paired validation only: DMSFA-FL={dms_score:.5f}; Fed-FeRe-style MLP={base_score:.5f}; "
                  f"DMSFA relative difference={rel:+.2f}%")
    print("\nSaved to:", output)
    print("HELD-OUT TEST CSV WAS NOT LOADED. EXPERIMENT IS EXPLORATORY ONLY.")

if __name__=="__main__":
    main()
