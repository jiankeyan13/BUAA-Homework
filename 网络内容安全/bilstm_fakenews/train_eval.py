"""
Main training and evaluation script for BiLSTM fake news detection.
Supports configurable data cleaning modes, truncation strategies, sample sizes,
model architectures, and outputs full metrics, ROC/PR arrays, confusion matrix,
training history, and best checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from data_utils import Vocabulary, load_or_merge_corpus, tokenize_corpus
from model import BiLSTMClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_tokenized_cache(
    mode: str,
    data_root: Path,
    cache_dir: Path,
    num_workers: int,
):
    """Load or build cached tokenized train/test lists (independent of split, pure text->tokens)."""
    cache_file = cache_dir / f"tokens_{mode}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as fp:
            return pickle.load(fp)

    train_df, test_df = load_or_merge_corpus(data_root, cache_dir)
    t0 = time.time()
    train_tokens = tokenize_corpus(train_df["Statement"].tolist(), mode=mode, num_workers=num_workers)
    test_tokens = tokenize_corpus(test_df["Statement"].tolist(), mode=mode, num_workers=num_workers)
    payload = {
        "train_tokens": train_tokens,
        "train_labels": train_df["Label"].to_numpy(dtype=np.int64),
        "test_tokens": test_tokens,
        "test_labels": test_df["Label"].to_numpy(dtype=np.int64),
    }
    tmp_file = cache_file.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp_file, "wb") as fp:
        pickle.dump(payload, fp, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_file, cache_file)
    print(f"[Cache] Tokenized mode={mode} in {time.time() - t0:.1f}s -> {cache_file}", flush=True)
    return payload


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []

    for x, lengths, y in loader:
        x = x.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        y_f = y.float().to(device, non_blocking=True)

        logits = model(x, lengths)
        loss = criterion(logits, y_f)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_n += bs

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(np.int64)

    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    auc = float(roc_auc_score(labels, probs))
    cm = confusion_matrix(labels, preds).tolist()
    return {
        "loss": total_loss / max(1, total_n),
        "acc": acc,
        "macro_f1": macro_f1,
        "roc_auc": auc,
        "cm": cm,
        "probs": probs,
        "preds": preds,
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser(description="BiLSTM Fake News Detection Experiment")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="../data/Combined_Corpus")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--clean-mode", type=str, default="alpha_clean", choices=["raw", "fix_basic", "alpha_clean", "paper_heavy"])
    parser.add_argument("--max-len", type=int, default=300)
    parser.add_argument("--truncation", type=str, default="head", choices=["head", "head_tail"])
    parser.add_argument("--vocab-size", type=int, default=30000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--arch", type=str, default="pool", choices=["last", "pool", "attn"])
    parser.add_argument("--embed-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=100)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--sample-train", type=int, default=0, help="If >0, stratified subsample training pool to N rows before train/val split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running {args.exp_name} on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)

    data_root = Path(args.data_root)
    cache_dir = Path(args.cache_dir)
    exp_dir = Path(args.out_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    payload = get_tokenized_cache(args.clean_mode, data_root, cache_dir, args.num_workers)
    train_tokens_all = payload["train_tokens"]
    train_labels_all = payload["train_labels"]
    test_tokens = payload["test_tokens"]
    test_labels = payload["test_labels"]

    # Optional stratified subsample of full training set (as allowed in homework instructions)
    all_idx = np.arange(len(train_labels_all))
    if args.sample_train > 0 and args.sample_train < len(all_idx):
        pool_idx, _ = train_test_split(
            all_idx,
            train_size=args.sample_train,
            stratify=train_labels_all,
            random_state=args.seed,
        )
    else:
        pool_idx = all_idx

    pool_labels = train_labels_all[pool_idx]
    tr_idx, val_idx = train_test_split(
        pool_idx,
        test_size=args.val_ratio,
        stratify=pool_labels,
        random_state=args.seed,
    )

    tr_tokens = [train_tokens_all[i] for i in tr_idx]
    tr_labels = train_labels_all[tr_idx]
    val_tokens = [train_tokens_all[i] for i in val_idx]
    val_labels = train_labels_all[val_idx]

    # Fit vocabulary strictly on training split only (NO leakage from val or test)
    vocab = Vocabulary(max_size=args.vocab_size, min_freq=args.min_freq).fit(tr_tokens)

    X_tr, L_tr = vocab.encode_corpus(tr_tokens, max_len=args.max_len, truncation=args.truncation)
    X_val, L_val = vocab.encode_corpus(val_tokens, max_len=args.max_len, truncation=args.truncation)
    X_te, L_te = vocab.encode_corpus(test_tokens, max_len=args.max_len, truncation=args.truncation)

    # Calculate OOV rate on val/test for diagnostics
    tr_oov = float((X_tr == 1).sum() / max(1, L_tr.sum()))
    val_oov = float((X_val == 1).sum() / max(1, L_val.sum()))
    te_oov = float((X_te == 1).sum() / max(1, L_te.sum()))

    print(
        f"[{args.exp_name}] pool={len(pool_idx)} (train={len(tr_idx)}, val={len(val_idx)}), "
        f"test={len(test_labels)}, vocab={len(vocab)}, OOV(tr/val/te)={tr_oov:.3f}/{val_oov:.3f}/{te_oov:.3f}",
        flush=True,
    )

    train_ds = TensorDataset(torch.from_numpy(X_tr).long(), torch.from_numpy(L_tr).long(), torch.from_numpy(tr_labels).long())
    val_ds = TensorDataset(torch.from_numpy(X_val).long(), torch.from_numpy(L_val).long(), torch.from_numpy(val_labels).long())
    test_ds = TensorDataset(torch.from_numpy(X_te).long(), torch.from_numpy(L_te).long(), torch.from_numpy(test_labels).long())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, pin_memory=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, pin_memory=True, num_workers=2)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        arch=args.arch,
        pad_idx=0,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    ckpt_path = exp_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for x, lengths, y in train_loader:
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            y_f = y.float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths)
            loss = criterion(logits, y_f)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = y.size(0)
            tr_loss_sum += loss.item() * bs
            preds = (logits.detach() >= 0.0).long().cpu()
            tr_correct += (preds == y).sum().item()
            tr_total += bs

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        val_res = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_res["macro_f1"])

        ep_rec = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_res["loss"],
            "val_acc": val_res["acc"],
            "val_macro_f1": val_res["macro_f1"],
            "val_roc_auc": val_res["roc_auc"],
            "lr": optimizer.param_groups[0]["lr"],
            "sec": round(time.time() - ep_t0, 2),
        }
        history.append(ep_rec)
        print(
            f"[{args.exp_name}] Epoch {epoch:02d}/{args.epochs} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={val_res['loss']:.4f} val_acc={val_res['acc']:.4f} val_f1={val_res['macro_f1']:.4f} | "
            f"{ep_rec['sec']}s",
            flush=True,
        )

        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[{args.exp_name}] Early stopping at epoch {epoch} (best epoch={best_epoch})", flush=True)
                break

    # Load best validation checkpoint and evaluate once on the full 7,011 test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    best_val_res = evaluate(model, val_loader, criterion, device)
    test_res = evaluate(model, test_loader, criterion, device)

    fpr, tpr, _ = roc_curve(test_res["labels"], test_res["probs"])
    prec, rec, _ = precision_recall_curve(test_res["labels"], test_res["probs"])
    cls_report = classification_report(
        test_res["labels"],
        test_res["preds"],
        target_names=["Fake (0)", "Real (1)"],
        digits=4,
    )

    summary = {
        "exp_name": args.exp_name,
        "config": vars(args),
        "n_train_pool": int(len(pool_idx)),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_labels)),
        "vocab_actual_size": len(vocab),
        "oov_rate": {"train": tr_oov, "val": val_oov, "test": te_oov},
        "best_epoch": best_epoch,
        "val_metrics": {
            "loss": best_val_res["loss"],
            "acc": best_val_res["acc"],
            "macro_f1": best_val_res["macro_f1"],
            "roc_auc": best_val_res["roc_auc"],
            "cm": best_val_res["cm"],
        },
        "test_metrics": {
            "loss": test_res["loss"],
            "acc": test_res["acc"],
            "macro_f1": test_res["macro_f1"],
            "roc_auc": test_res["roc_auc"],
            "cm": test_res["cm"],
        },
        "classification_report": cls_report,
        "history": history,
        "total_sec": round(time.time() - t_start, 2),
    }

    with open(exp_dir / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    np.savez_compressed(
        exp_dir / "test_predictions.npz",
        labels=test_res["labels"],
        probs=test_res["probs"],
        preds=test_res["preds"],
        fpr=fpr,
        tpr=tpr,
        prec=prec,
        rec=rec,
    )

    print(f"\n=== [{args.exp_name}] TEST RESULTS (best_epoch={best_epoch}, {summary['total_sec']}s) ===", flush=True)
    print(f"Test Accuracy : {test_res['acc']:.4f}", flush=True)
    print(f"Test Macro-F1 : {test_res['macro_f1']:.4f}", flush=True)
    print(f"Test ROC-AUC  : {test_res['roc_auc']:.4f}", flush=True)
    print(f"Confusion Matrix (rows=True [0,1], cols=Pred [0,1]): {test_res['cm']}", flush=True)
    print(cls_report, flush=True)


if __name__ == "__main__":
    main()
