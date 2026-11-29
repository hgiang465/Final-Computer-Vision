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


# Tham số tăng cường dữ liệu (đơn vị: toạ độ landmark chuẩn hoá theo ảnh, trừ khi ghi khác).
AUG = dict(
    speed=(0.8, 1.25),      # hệ số tốc độ: >1 ký nhanh hơn (giữ frame biên), <1 chậm hơn / cắt bớt
    shift=0.10,             # trượt thời gian tối đa, tỉ lệ theo độ dài chuỗi
    amplitude=(0.8, 1.25),  # co/giãn biên độ cử động tay so với thân (tay dài/ngắn, ký to/nhỏ)
    rot_std_deg=6.0, rot_max_deg=12.0,
    xy_scale=(0.9, 1.1),    # co giãn x/y độc lập
    noise=(0.0005, 0.002),  # nhiễu landmark mỗi frame (jitter thật của MediaPipe cỡ ~0.002)
    drop_frame=0.03,        # xác suất rớt tay từng frame
    mask_prob=0.3,          # xác suất rớt tay cả một đoạn liên tiếp
)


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
    """Tăng cường trên landmark thô, mô phỏng khác biệt giữa người ký.
    Đặc trưng đã bất biến theo tịnh tiến và co giãn đều (chuẩn hoá theo vai/cổ tay) nên KHÔNG tăng cường
    những thứ đó; chỉ tạo biến thiên mà đặc trưng thực sự nhạy cảm:
    tốc độ + trượt thời gian, biên độ cử động tay so với thân, xoay nhẹ, co giãn x/y độc lập,
    nhiễu landmark, rớt tay (từng frame và cả đoạn)."""
    a = AUG
    T = s["hands"].shape[0]
    # --- thời gian: tốc độ + trượt, lấy mẫu quanh tâm chuỗi, kẹp ở biên (giữ frame đầu/cuối)
    speed = float(np.exp(rng.uniform(np.log(a["speed"][0]), np.log(a["speed"][1]))))
    shift = rng.uniform(-a["shift"], a["shift"]) * T
    pos = (T - 1) / 2.0 + speed * (np.arange(T) - (T - 1) / 2.0) + shift
    idx = np.clip(np.round(pos).astype(int), 0, T - 1)
    hands, pose = s["hands"][idx].copy(), s["pose"][idx].copy()
    hp, pp = s["hand_present"][idx].copy(), s["pose_present"][idx].copy()

    # --- biên độ: kéo cổ tay/khuỷu và cả bàn tay ra xa/vào gần tâm hai vai (giữ nguyên hình dạng bàn tay)
    k = float(np.exp(rng.uniform(np.log(a["amplitude"][0]), np.log(a["amplitude"][1]))))
    center = (pose[:, 11, :2] + pose[:, 12, :2]) / 2.0
    for j in (13, 14, 15, 16):
        pose[:, j, :2] = center + k * (pose[:, j, :2] - center)
    hands[..., :2] += ((k - 1.0) * (hands[:, :, 0, :2] - center[:, None, :]))[:, :, None, :]

    # --- hình học: xoay nhẹ + co giãn x/y độc lập quanh tâm ảnh
    ang = np.deg2rad(np.clip(rng.normal(0, a["rot_std_deg"]), -a["rot_max_deg"], a["rot_max_deg"]))
    c, sn = np.cos(ang), np.sin(ang)
    sx, sy = rng.uniform(*a["xy_scale"], 2)

    def transform(arr):
        x, y = arr[..., 0] - 0.5, arr[..., 1] - 0.5
        arr[..., 0], arr[..., 1] = sx * (c * x - sn * y) + 0.5, sy * (sn * x + c * y) + 0.5
    transform(hands)
    transform(pose)

    # --- nhiễu landmark
    amp = rng.uniform(*a["noise"])
    hands += rng.normal(0, amp, hands.shape).astype(np.float32)
    pose += rng.normal(0, amp, pose.shape).astype(np.float32)

    # --- rớt tay: từng frame + (tuỳ chọn) một đoạn liên tiếp
    hp = hp & ~(rng.random(hp.shape) < a["drop_frame"])
    if T > 8 and rng.random() < a["mask_prob"]:
        L = int(rng.integers(1, max(2, T // 8) + 1))
        s0 = int(rng.integers(0, T - L + 1))
        hp[s0:s0 + L] = False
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


def choose_epoch(curves):
    """Chọn MỘT số epoch chung từ đường val macro-F1 trung bình qua tất cả các fold (làm mượt 3 epoch).
    Ổn định hơn nhiều so với chọn epoch riêng theo từng người validation (rất nhiễu: 5, 6, 8, 11, 16...)."""
    mean_curve = np.mean(np.array(list(curves.values()), dtype=np.float64), axis=0)
    padded = np.pad(mean_curve, 1, mode="edge")
    smooth = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
    best = int(np.argmax(smooth)) + 1
    return best, mean_curve, smooth


def run(gesture_dir=None, models_dir=None, results_dir=None, archs=("lstm", "gru"), epochs=15,
        hidden=64, layers=2, aug=3, final_arch=None, seed=0, dropout=0.4, weight_decay=1e-3,
        lr=1e-3, input_noise=0.1, label_smoothing=0.1, tag=None, train_final=True):
    gesture_dir = gesture_dir or config.GESTURE_DIR
    models_dir = models_dir or config.MODELS_DIR
    results_dir = results_dir or config.RESULTS_DIR
    if tag:                              # chạy nhiều seed / ablation mà không ghi đè nhau
        models_dir, results_dir = models_dir / tag, results_dir / tag
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hp = dict(dropout=dropout, weight_decay=weight_decay, lr=lr, input_noise=input_noise,
              label_smoothing=label_smoothing)

    samples = load_samples(gesture_dir)
    if not samples:
        raise SystemExit(f"Không có dữ liệu trong {gesture_dir}. Hãy chạy collect_gesture.py trước.")
    present = {s["label"] for s in samples}
    classes = [l for l in load_labels(config.LABELS_GESTURE) if l in present]
    classes += sorted(present - set(classes))
    c2i = {c: i for i, c in enumerate(classes)}
    people = sorted({s["person"] for s in samples})
    persons = np.array([s["person"] for s in samples])
    print(f"{len(samples)} mẫu | {len(classes)} cử chỉ | người thu: {people} | thiết bị: {device} | seed={seed}")
    if len(people) < 3:
        raise ValueError("Cần ít nhất 3 signer để tách train, validation và test theo người.")
    rng = np.random.default_rng(seed)                       # tăng cường dữ liệu: đổi theo seed
    # cách chia fold cố định (không phụ thuộc seed) để các lần chạy so sánh được với nhau
    signer_order = np.random.default_rng(0).permutation(people).tolist()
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
                         **hp, "augmentation": AUG, "epoch_selection": "mean_validation_macro_f1_curve",
                         "seed": seed, "tag": tag}}
    epoch_rows = []
    validation_scores, best_epochs = {}, {}

    for arch in archs:
        print(f"\n===== {arch.upper()} =====")
        t0 = time.time()

        # ---- Bước 1: huấn luyện từng fold trên train, ghi đường val macro-F1 (không early stopping)
        curves = {}
        for tr, va, te, test_signer, val_signer in folds:
            train_samples = [samples[i] for i in tr]
            val_samples = [samples[i] for i in va]
            Xtr, ytr = build_xy(train_samples, c2i, aug, rng)
            Xtr_eval, ytr_eval = build_xy(train_samples, c2i, 0, rng)
            Xval, yval = build_xy(val_samples, c2i, 0, rng)
            print(f"  [chọn epoch] train={sorted({samples[i]['person'] for i in tr})}, "
                  f"validation={val_signer}, test={test_signer}")
            _, _, _, history = train_model(
                Xtr, ytr, arch, len(classes), epochs, hidden, layers, device, seed,
                verbose=True, validation_data=(Xval, yval), train_eval_data=(Xtr_eval, ytr_eval),
                return_history=True, patience=epochs + 1, **hp)
            for row in history:
                epoch_rows.append({"phase": "validation", "arch": arch, "test_signer": test_signer,
                                   "validation_signer": val_signer, **row})
            curves[test_signer] = [r["validation_macro_f1"] for r in history]

        best_epoch, mean_curve, smooth = choose_epoch(curves)
        print(f"  -> epoch chung chọn theo val macro-F1 trung bình: {best_epoch}/{epochs} "
              f"(val F1 trung bình tại đó: {mean_curve[best_epoch - 1]:.3f})")

        # ---- Bước 2: huấn luyện lại trên train+validation, dừng ở epoch chung, đánh giá trên test
        yt_all, yp_all, per, per_f1 = [], [], {}, {}
        for tr, va, te, test_signer, val_signer in folds:
            fit_samples = [samples[i] for i in np.concatenate([tr, va])]
            test_samples = [samples[i] for i in te]
            Xte, yte = build_xy(test_samples, c2i, 0, rng)
            Xfit, yfit = build_xy(fit_samples, c2i, aug, rng)
            model, mean, std = train_model(
                Xfit, yfit, arch, len(classes), epochs, hidden, layers, device, seed,
                stop_after=best_epoch, **hp)
            yp = predict(model, mean, std, Xte, device)
            per[test_signer] = float(accuracy_score(yte, yp))
            per_f1[test_signer] = float(f1_score(yte, yp, average="macro", zero_division=0))
            yt_all.extend(yte.tolist())
            yp_all.extend(yp.tolist())
            print(f"  test {test_signer}: acc={per[test_signer]:.3f} macroF1={per_f1[test_signer]:.3f}")

        m = metrics_of(yt_all, yp_all)
        validation_mean = float(mean_curve[best_epoch - 1])
        validation_scores[arch] = validation_mean
        best_epochs[arch] = best_epoch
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
                                  "best_epoch": best_epoch,
                                  "best_epoch_per_test_signer": {s: best_epoch for s in per},
                                  "validation_curve_mean": mean_curve.tolist(),
                                  "per_class": pc,
                                  "top_confusions": top_confusions(names[yt_all], names[yp_all], classes),
                                  "evaluation": "nested_leave_one_signer_out",
                                  "latency_ms_per_sequence_cpu": float(latency),
                                  "parameters": int(sum(p.numel() for p in model.parameters())),
                                  "train_eval_seconds": float(time.time() - t0)}
        # Lưu ý: validation macro-F1 ở đây là số tại epoch được chọn trên chính các người validation,
        # nên hơi lạc quan; chỉ dùng để so sánh kiến trúc. Số báo cáo là test.
        print(f"  {arch.upper()}: test acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} | "
              f"validation macroF1={validation_mean:.3f} (lạc quan)")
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
    epoch_metrics_path = results_dir / "gesture_epoch_metrics.csv"
    report["best_model"] = final_arch

    if train_final:
        final_stop = best_epochs.get(final_arch, epochs)
        print(f"\nHuấn luyện lại {final_arch.upper()} trên toàn bộ dữ liệu "
              f"(dừng ở epoch {final_stop}/{epochs}) để dùng cho app...")
        print("  Lưu ý: số liệu epoch dưới đây chỉ là train; đánh giá khái quát hoá hãy xem các fold ở trên.")
        Xall, yall = build_xy(samples, c2i, aug, rng)
        Xall_eval, yall_eval = build_xy(samples, c2i, 0, rng)
        model, mean, std, final_history = train_model(
            Xall, yall, final_arch, len(classes), epochs, hidden, layers, device, seed, True,
            train_eval_data=(Xall_eval, yall_eval), return_history=True, stop_after=final_stop, **hp)
        for row in final_history:
            epoch_rows.append({"phase": "final_full_data", "arch": final_arch, "test_signer": None,
                               "validation_signer": None, **row})
        report["config"]["final_stop_epoch"] = final_stop
        torch.save({"state_dict": model.to("cpu").state_dict(), "arch": final_arch, "classes": classes,
                    "input_dim": int(Xall.shape[-1]), "hidden": hidden, "layers": layers, "mean": mean,
                    "std": std, "seq_len": config.SEQ_LEN, "seq_seconds": config.SEQ_SECONDS},
                   models_dir / "gesture_model.pt")
        print(f"Đã lưu {models_dir / 'gesture_model.pt'}")
    pd.DataFrame(epoch_rows).to_csv(epoch_metrics_path, index=False, encoding="utf-8-sig")
    report["epoch_metrics_csv"] = str(epoch_metrics_path)
    with open(results_dir / "gesture_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu {results_dir / 'gesture_metrics.json'} và {epoch_metrics_path}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="chạy thử nhanh (ít epoch)")
    ap.add_argument("--epochs", type=int, default=15, help="tổng epoch (cũng là T_max của lịch lr cosine)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--aug", type=int, default=3, help="số bản tăng cường dữ liệu cho mỗi mẫu")
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--input-noise", type=float, default=0.1,
                    help="độ lệch chuẩn nhiễu Gaussian thêm vào đặc trưng (đã chuẩn hoá) khi train")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0, help="seed huấn luyện + tăng cường (fold luôn cố định)")
    ap.add_argument("--tag", default=None,
                    help="ghi kết quả/mô hình vào thư mục con này (để chạy nhiều seed hoặc ablation)")
    ap.add_argument("--no-final", action="store_true", help="bỏ bước huấn luyện lại toàn bộ dữ liệu để lưu mô hình")
    ap.add_argument("--archs", nargs="+", default=["lstm", "gru"], choices=["lstm", "gru"])
    ap.add_argument("--final", choices=["lstm", "gru"], default=None, help="ép chọn kiến trúc lưu cho app")
    a = ap.parse_args()
    run(epochs=8 if a.quick else a.epochs, hidden=a.hidden, layers=a.layers, aug=1 if a.quick else a.aug,
        archs=tuple(a.archs), final_arch=a.final, dropout=a.dropout, weight_decay=a.weight_decay,
        lr=a.lr, input_noise=a.input_noise, label_smoothing=a.label_smoothing, seed=a.seed, tag=a.tag,
        train_final=not a.no_final)
