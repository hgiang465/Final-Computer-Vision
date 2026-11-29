import argparse
import copy
import json
import time
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
 
from vsl import config
from vsl.features import load_labels, sequence_features
from vsl.gesture_model import SeqClassifier
from vsl.reporting import mean_std, per_class_table, top_confusions
 
 
def load_samples(gesture_dir):
   samples = []
   for p in sorted(gesture_dir.glob("*/*.npz")):
       z = np.load(p, allow_pickle=False)
       samples.append({"hands": z["hands"], "hand_present": z["hand_present"], "pose": z["pose"],
                       "pose_present": z["pose_present"], "person": str(z["person"]), "label": str(z["label"])})
   return samples
 
 
def featurize(s):
   return sequence_features(s["hands"], s["hand_present"], s["pose"], s["pose_present"])
 
 
def augment(s, rng):
   """Tăng cường trên landmark thô, mô phỏng khác biệt giữa người ký:
   đổi tốc độ, trượt thời gian, xoay nhẹ, co giãn x/y độc lập (tỉ lệ tay/vai khác nhau),
   nhiễu với biên độ ngẫu nhiên theo chuỗi, rớt tay ngẫu nhiên."""
   T = s["hands"].shape[0]
   frac = rng.uniform(0.7, 1.0)
   start = rng.uniform(0, (1 - frac) * (T - 1))
   idx = np.clip(np.round(np.linspace(start, start + frac * (T - 1), T)).astype(int), 0, T - 1)
   # trượt chuỗi theo thời gian (nét vẽ dấu có thể nằm sớm/muộn trong cửa sổ), giữ nguyên frame biên
   shift = int(round(rng.uniform(-0.25, 0.25) * T))
   idx = idx[np.clip(np.arange(T) - shift, 0, T - 1)]
   hands, pose = s["hands"][idx].copy(), s["pose"][idx].copy()
   hp, pp = s["hand_present"][idx].copy(), s["pose_present"][idx].copy()
   ang = np.deg2rad(np.clip(rng.normal(0, 6), -12, 12))
   c, sn = np.cos(ang), np.sin(ang)
   sx, sy = rng.uniform(0.9, 1.1, 2)
 
   def transform(a):
       x, y = a[..., 0] - 0.5, a[..., 1] - 0.5
       a[..., 0], a[..., 1] = sx * (c * x - sn * y) + 0.5, sy * (sn * x + c * y) + 0.5
   transform(hands)
   transform(pose)
   amp = rng.uniform(0.002, 0.008)
   hands += rng.normal(0, amp, hands.shape).astype(np.float32)
   pose += rng.normal(0, amp, pose.shape).astype(np.float32)
   drop = rng.random(hp.shape) < 0.03
   hp = hp & ~drop
   hands[~hp] = 0                      # tay vắng mặt: luôn bằng 0 (không để giá trị rác sau xoay/nhiễu)
   pose[~pp] = 0
   return {**s, "hands": hands, "pose": pose, "hand_present": hp, "pose_present": pp}
 
 
def build_xy(samples, class_to_idx, aug_factor, rng):
   X, y = [], []
   for s in samples:
       X.append(featurize(s)); y.append(class_to_idx[s["label"]])
       for _ in range(aug_factor):
           X.append(featurize(augment(s, rng))); y.append(class_to_idx[s["label"]])
   return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)
 
 
def metrics_of(yt, yp):
   return {"accuracy": float(accuracy_score(yt, yp)),
           "macro_precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
           "macro_recall": float(recall_score(yt, yp, average="macro", zero_division=0)),
           "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0))}
 
 
# huấn luyện
def train_model(Xtr, ytr, arch, num_classes, epochs, hidden, layers, device, seed=0, verbose=False,
               validation_data=None, train_eval_data=None, return_history=False, dropout=0.4,
               weight_decay=1e-3, patience=8, min_delta=0.005, lr=1e-3, input_noise=0.1,
               label_smoothing=0.1, stop_after=None):
   """`epochs` quyết định lịch lr (cosine T_max). `stop_after` (nếu có) dừng sớm ở epoch đó
   nhưng GIỮ NGUYÊN lịch lr, để quỹ đạo huấn luyện khớp với quỹ đạo đã dùng để chọn epoch."""
   if patience < 1:
       raise ValueError("patience phải lớn hơn hoặc bằng 1.")
   if min_delta < 0:
       raise ValueError("min_delta không được âm.")
   torch.manual_seed(seed)
   mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
   std = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
   Xn = torch.tensor((Xtr - mean) / std)
   yt = torch.tensor(ytr)
   X_train_eval, y_train_eval = train_eval_data or (Xtr, ytr)
   X_train_eval = torch.tensor((X_train_eval - mean) / std).to(device)
   y_train_eval = torch.tensor(y_train_eval).to(device)
   if validation_data is not None:
       Xval, yval = validation_data
       Xval = torch.tensor((Xval - mean) / std).to(device)
       yval = torch.tensor(yval).to(device)
   model = SeqClassifier(Xtr.shape[-1], num_classes, arch, hidden, layers, dropout=dropout).to(device)
   opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
   sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
   loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
   eval_loss_fn = nn.CrossEntropyLoss()
   n, bs = len(Xn), 64
   history = []
   best_state = None
   best_validation_f1 = float("-inf")
   patience_best_f1 = float("-inf")
   epochs_without_improvement = 0
   n_epochs = min(epochs, stop_after) if stop_after else epochs
   for ep in range(n_epochs):
       model.train()
       perm = torch.randperm(n)
       for i in range(0, n, bs):
           b = perm[i:i + bs]
           xb, yb = Xn[b].to(device), yt[b].to(device)
           if input_noise > 0:
               xb = xb + input_noise * torch.randn_like(xb)
           opt.zero_grad()
           loss = loss_fn(model(xb), yb)
           loss.backward()
           nn.utils.clip_grad_norm_(model.parameters(), 1.0)
           opt.step()
       sched.step()
       model.eval()
       with torch.no_grad():
           train_logits = model(X_train_eval)
           train_pred = train_logits.argmax(1).cpu().numpy()
           row = {"epoch": ep + 1,
                  "train_loss": float(eval_loss_fn(train_logits, y_train_eval).item()),
                  **{f"train_{k}": v for k, v in metrics_of(y_train_eval.cpu().numpy(), train_pred).items()}}
           if validation_data is not None:
               val_logits = model(Xval)
               val_pred = val_logits.argmax(1).cpu().numpy()
               row.update({"validation_loss": float(eval_loss_fn(val_logits, yval).item()),
                           **{f"validation_{k}": v
                              for k, v in metrics_of(yval.cpu().numpy(), val_pred).items()}})
               val_f1 = row["validation_macro_f1"]
               if val_f1 > best_validation_f1:
                   best_validation_f1 = val_f1
                   best_state = copy.deepcopy(model.state_dict())
               if val_f1 > patience_best_f1 + min_delta:
                   patience_best_f1 = val_f1
                   epochs_without_improvement = 0
               else:
                   epochs_without_improvement += 1
           else:
               row.update({"validation_loss": None, "validation_accuracy": None,
                           "validation_macro_precision": None, "validation_macro_recall": None,
                           "validation_macro_f1": None})
       history.append(row)
       if verbose:
           msg = (f"    epoch {ep + 1}/{n_epochs} | train loss={row['train_loss']:.4f} "
                  f"acc={row['train_accuracy']:.3f} macroF1={row['train_macro_f1']:.3f}")
           if validation_data is not None:
               msg += (f" | val loss={row['validation_loss']:.4f} "
                       f"acc={row['validation_accuracy']:.3f} "
                       f"macroF1={row['validation_macro_f1']:.3f}")
           print(msg)
       if validation_data is not None and epochs_without_improvement >= patience:
           if verbose:
               print(f"    early stopping: no validation macro-F1 improvement for {patience} epochs")
           break
   if best_state is not None:
       model.load_state_dict(best_state)
   result = (model.eval(), mean.astype(np.float32), std.astype(np.float32))
   return (*result, history) if return_history else result
 
 
@torch.no_grad()
def predict(model, mean, std, X, device):
   out = model(torch.tensor((X - mean) / std).to(device))
   return out.argmax(1).cpu().numpy()
 
 
def plot_cm(cm, classes, title, path):
   n = len(classes)
   fig, ax = plt.subplots(figsize=(max(6, n * 0.45), max(5, n * 0.45)))
   ax.imshow(cm, cmap="Blues")
   ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=90)
   ax.set_yticks(range(n)); ax.set_yticklabels(classes)
   ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title(title)
   fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
 
 
def run(gesture_dir=None, models_dir=None, results_dir=None, archs=("lstm", "gru"), epochs=30,
       hidden=64, layers=2, aug=3, final_arch=None, seed=0, dropout=0.4, weight_decay=1e-3,
       patience=8, min_delta=0.005, lr=1e-3, input_noise=0.1, label_smoothing=0.1):
   gesture_dir = gesture_dir or config.GESTURE_DIR
   models_dir = models_dir or config.MODELS_DIR
   results_dir = results_dir or config.RESULTS_DIR
   models_dir.mkdir(parents=True, exist_ok=True)
   results_dir.mkdir(parents=True, exist_ok=True)
   device = "cuda" if torch.cuda.is_available() else "cpu"
   hp = dict(dropout=dropout, weight_decay=weight_decay, patience=patience, min_delta=min_delta,
             lr=lr, input_noise=input_noise, label_smoothing=label_smoothing)
 
   samples = load_samples(gesture_dir)
   if not samples:
       raise SystemExit(f"Không có dữ liệu trong {gesture_dir}. Hãy chạy collect_gesture.py trước.")
   present = {s["label"] for s in samples}
   classes = [l for l in load_labels(config.LABELS_GESTURE) if l in present]
   classes += sorted(present - set(classes))
   c2i = {c: i for i, c in enumerate(classes)}
   people = sorted({s["person"] for s in samples})
   persons = np.array([s["person"] for s in samples])
   print(f"{len(samples)} mẫu | {len(classes)} cử chỉ | người thu: {people} | thiết bị: {device}")
   if len(people) < 3:
       raise ValueError("Cần ít nhất 3 signer để tách train, validation và test theo người.")
   rng = np.random.default_rng(seed)
   signer_order = rng.permutation(people).tolist()
   validation_for_test = {
       test_signer: signer_order[(i + 1) % len(signer_order)]
       for i, test_signer in enumerate(signer_order)
   }
   folds = []
   for test_signer in signer_order:
       val_signer = validation_for_test[test_signer]
       train_signers = set(people) - {test_signer, val_signer}
       train_idx = np.where(np.isin(persons, list(train_signers)))[0]
       val_idx = np.where(persons == val_signer)[0]
       test_idx = np.where(persons == test_signer)[0]
       folds.append((train_idx, val_idx, test_idx, test_signer, val_signer))
 
   report = {"n_samples": len(samples), "classes": classes, "signers": people, "models": {},
             "evaluation": "nested_leave_one_signer_out",
             "validation_signer_per_test_signer": validation_for_test,
             "config": {"epochs": epochs, "hidden": hidden, "layers": layers, "aug_factor": aug,
                        **hp, "early_stopping_metric": "validation_macro_f1", "seed": seed}}
   epoch_rows = []
   validation_scores, best_epochs = {}, {}
 
   for arch in archs:
       print(f"\n===== {arch.upper()} =====")
       t0 = time.time()
       yt_all, yp_all, per, per_f1 = [], [], {}, {}
       arch_validation_scores, arch_best_epochs = {}, {}
       for tr, va, te, test_signer, val_signer in folds:
           train_samples = [samples[i] for i in tr]
           val_samples = [samples[i] for i in va]
           fit_samples = train_samples + val_samples
           test_samples = [samples[i] for i in te]
           Xtr, ytr = build_xy(train_samples, c2i, aug, rng)
           Xtr_eval, ytr_eval = build_xy(train_samples, c2i, 0, rng)
           Xval, yval = build_xy(val_samples, c2i, 0, rng)
           Xte, yte = build_xy(test_samples, c2i, 0, rng)
           print(f"  fold: train={sorted({samples[i]['person'] for i in tr})}, "
                 f"validation={val_signer}, test={test_signer}")
           _, _, _, history = train_model(
               Xtr, ytr, arch, len(classes), epochs, hidden, layers, device, seed,
               verbose=True, validation_data=(Xval, yval), train_eval_data=(Xtr_eval, ytr_eval),
               return_history=True, **hp)
           for row in history:
               epoch_rows.append({"phase": "validation", "arch": arch, "test_signer": test_signer,
                                  "validation_signer": val_signer, **row})
           best_row = max(history, key=lambda row: row["validation_macro_f1"])
           best_epoch = best_row["epoch"]
           arch_validation_scores[test_signer] = best_row["validation_macro_f1"]
           arch_best_epochs[test_signer] = best_epoch
 
           # huấn luyện lại trên train + validation: GIỮ lịch lr gốc (epochs), dừng ở best_epoch
           Xfit, yfit = build_xy(fit_samples, c2i, aug, rng)
           model, mean, std = train_model(
               Xfit, yfit, arch, len(classes), epochs, hidden, layers, device, seed,
               stop_after=best_epoch, **hp)
           yp = predict(model, mean, std, Xte, device)
           per[test_signer] = float(accuracy_score(yte, yp))
           per_f1[test_signer] = float(f1_score(yte, yp, average="macro", zero_division=0))
           yt_all.extend(yte.tolist())
           yp_all.extend(yp.tolist())
           print(f"  test {test_signer}: acc={per[test_signer]:.3f}; "
                 f"epoch tốt nhất theo val_macroF1={best_epoch}")
 
       m = metrics_of(yt_all, yp_all)
       validation_mean = float(np.mean(list(arch_validation_scores.values())))
       validation_scores[arch] = validation_mean
       best_epochs[arch] = arch_best_epochs
       model_cpu = model.to("cpu")
       x1 = torch.tensor((Xte[:1] - mean) / std)
       with torch.no_grad():
           for _ in range(5):
               model_cpu(x1)
           t = time.perf_counter()
           for _ in range(50):
               model_cpu(x1)
       latency = (time.perf_counter() - t) / 50 * 1000
       names = np.array(classes)
       pc = per_class_table(names[yt_all], names[yp_all], classes)
       report["models"][arch] = {**m, "per_signer_accuracy": per, "per_signer_macro_f1": per_f1,
                                 "signer_mean_std": {"accuracy": mean_std(per.values()),
                                                     "macro_f1": mean_std(per_f1.values())},
                                 "validation_macro_f1_mean": validation_mean,
                                 "best_epoch_per_test_signer": arch_best_epochs,
                                 "per_class": pc,
                                 "top_confusions": top_confusions(names[yt_all], names[yp_all], classes),
                                 "evaluation": "nested_leave_one_signer_out",
                                 "latency_ms_per_sequence_cpu": float(latency),
                                 "parameters": int(sum(p.numel() for p in model.parameters())),
                                 "train_eval_seconds": float(time.time() - t0)}
       print(f"  {arch.upper()}: test acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} | "
             f"validation macroF1={validation_mean:.3f}")
       pd.DataFrame(pc).round(4).to_csv(results_dir / f"gesture_per_class_{arch}.csv",
                                        index=False, encoding="utf-8-sig")
       ms = report["models"][arch]["signer_mean_std"]
       print(f"  giữa các người: accuracy {ms['accuracy']['mean']:.3f} ± {ms['accuracy']['std']:.3f} | "
             f"macro-F1 {ms['macro_f1']['mean']:.3f} ± {ms['macro_f1']['std']:.3f}")
       print("  5 lớp yếu nhất (F1):",
             ", ".join(f"{r['label']} {r['f1']:.2f}" for r in sorted(pc, key=lambda r: r["f1"])[:5]))
       cm = confusion_matrix(yt_all, yp_all, labels=list(range(len(classes))))
       plot_cm(cm, classes, f"Confusion matrix - {arch.upper()}", results_dir / f"gesture_confusion_{arch}.png")
 
   best_arch = max(archs, key=validation_scores.get)
   final_arch = final_arch or best_arch
   final_stop = None
   if final_arch in best_epochs:
       final_stop = max(1, int(np.median(list(best_epochs[final_arch].values()))))
   print(f"\nHuấn luyện lại {final_arch.upper()} trên toàn bộ dữ liệu "
         f"(dừng ở epoch {final_stop or epochs}/{epochs}) để dùng cho app...")
   print("  Lưu ý: số liệu epoch dưới đây chỉ là train; đánh giá khái quát hoá hãy xem các fold ở trên.")
   Xall, yall = build_xy(samples, c2i, aug, rng)
   Xall_eval, yall_eval = build_xy(samples, c2i, 0, rng)
   model, mean, std, final_history = train_model(
       Xall, yall, final_arch, len(classes), epochs, hidden, layers, device, seed, True,
       train_eval_data=(Xall_eval, yall_eval), return_history=True, stop_after=final_stop, **hp)
   for row in final_history:
       epoch_rows.append({"phase": "final_full_data", "arch": final_arch, "test_signer": None,
                          "validation_signer": None, **row})
   epoch_metrics_path = results_dir / "gesture_epoch_metrics.csv"
   pd.DataFrame(epoch_rows).to_csv(epoch_metrics_path, index=False, encoding="utf-8-sig")
   report["epoch_metrics_csv"] = str(epoch_metrics_path)
   report["config"]["final_stop_epoch"] = final_stop or epochs
   torch.save({"state_dict": model.to("cpu").state_dict(), "arch": final_arch, "classes": classes,
               "input_dim": int(Xall.shape[-1]), "hidden": hidden, "layers": layers, "mean": mean, "std": std,
               "seq_len": config.SEQ_LEN, "seq_seconds": config.SEQ_SECONDS},
              models_dir / "gesture_model.pt")
   report["best_model"] = final_arch
   with open(results_dir / "gesture_metrics.json", "w", encoding="utf-8") as f:
       json.dump(report, f, ensure_ascii=False, indent=2)
   print(f"Đã lưu models/gesture_model.pt, results/gesture_metrics.json và {epoch_metrics_path}")
   return report
 
 
if __name__ == "__main__":
   ap = argparse.ArgumentParser()
   ap.add_argument("--quick", action="store_true", help="chạy thử nhanh (ít epoch)")
   ap.add_argument("--epochs", type=int, default=30)
   ap.add_argument("--hidden", type=int, default=64)
   ap.add_argument("--layers", type=int, default=2)
   ap.add_argument("--aug", type=int, default=3, help="số bản tăng cường dữ liệu cho mỗi mẫu")
   ap.add_argument("--dropout", type=float, default=0.4)
   ap.add_argument("--weight-decay", type=float, default=1e-3)
   ap.add_argument("--lr", type=float, default=1e-3)
   ap.add_argument("--input-noise", type=float, default=0.1,
                   help="độ lệch chuẩn nhiễu Gaussian thêm vào đặc trưng (đã chuẩn hoá) khi train")
   ap.add_argument("--label-smoothing", type=float, default=0.1)
   ap.add_argument("--patience", type=int, default=8, help="số epoch chờ trước khi early stopping")
   ap.add_argument("--min-delta", type=float, default=0.005,
                   help="mức macro-F1 tối thiểu để tính là cải thiện")
   ap.add_argument("--archs", nargs="+", default=["lstm", "gru"], choices=["lstm", "gru"])
   ap.add_argument("--final", choices=["lstm", "gru"], default=None, help="ép chọn kiến trúc lưu cho app")
   a = ap.parse_args()
   run(epochs=8 if a.quick else a.epochs, hidden=a.hidden, layers=a.layers, aug=1 if a.quick else a.aug,
       archs=tuple(a.archs), final_arch=a.final, dropout=a.dropout, weight_decay=a.weight_decay,
       patience=a.patience, min_delta=a.min_delta, lr=a.lr, input_noise=a.input_noise,
       label_smoothing=a.label_smoothing)
