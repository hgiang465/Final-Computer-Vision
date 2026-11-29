"""THÍ NGHIỆM ABLATION: bỏ/đổi TỪNG thành phần của hệ thống rồi đo xem kết quả thay đổi bao nhiêu.

Ablation trả lời câu hỏi: "thành phần này có thật sự cần không?" Mỗi dòng của bảng là một phiên bản của hệ thống,
các phiên bản chỉ khác nhau ĐÚNG MỘT điểm, và đều được đánh giá bằng cùng một cách (leave-one-signer-out:
lần lượt giữ lại 1 người làm tập test, train bằng những người còn lại).

Cách chạy (từ thư mục gốc project):
    python -m scripts.ablation alphabet              # chữ cái: ảnh hưởng của chuẩn hóa, lật gương, toạ độ z
    python -m scripts.ablation gesture               # cử chỉ: ảnh hưởng của pose, vận tốc, điểm thân trên
    python -m scripts.ablation all
Tuỳ chọn:  --quick (chạy nhanh để thử)   --models RandomForest MLP   --arch gru|lstm   --epochs 40   --aug 3
Kết quả:   results/ablation_<alphabet|gesture>.csv / .json / .png   (bảng + biểu đồ để đưa vào báo cáo)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vsl import config
from vsl.features import GESTURE_DIM, hand_scale
from vsl.reporting import mean_std
from scripts.train_alphabet import clean_label


# =====================================================================================
# PHẦN 1: CHỮ CÁI. Mỗi "biến thể" là một cách biến 21 điểm landmark thành vector đặc trưng.
# =====================================================================================
def feat_raw(raw):
    """1. Không chuẩn hóa: dùng toạ độ thô trong ảnh. Tay ở chỗ khác/xa hơn thì số liệu khác hẳn."""
    return raw.reshape(len(raw), -1)


def _translate(raw):
    return raw - raw[:, 0:1, :]                                  # trừ toạ độ cổ tay -> bất biến VỊ TRÍ


def _scale(rel):
    s = np.linalg.norm(rel[..., :2], axis=-1).max(axis=-1)       # kích thước bàn tay
    return np.where(s < 1e-6, 1.0, s)


def feat_translate(raw):
    """2. Chỉ trừ cổ tay: bất biến vị trí, nhưng còn phụ thuộc khoảng cách tới camera."""
    return _translate(raw).reshape(len(raw), -1)


def feat_translate_scale(raw):
    """3. Trừ cổ tay + chia kích thước bàn tay (cách đang dùng): bất biến vị trí và khoảng cách."""
    rel = _translate(raw)
    return (rel / _scale(rel)[:, None, None]).reshape(len(raw), -1)


def feat_no_z(raw):
    """6. Như 3 nhưng BỎ toạ độ z (chỉ dùng x, y): kiểm tra độ sâu do MediaPipe ước lượng có ích không."""
    rel = _translate(raw)
    return (rel / _scale(rel)[:, None, None])[..., :2].reshape(len(raw), -1)


def feat_rotate(raw):
    """5. Như 3 + xoay bàn tay cho hướng cổ tay -> gốc ngón giữa luôn chỉ lên: bất biến cả góc nghiêng cổ tay."""
    rel = _translate(raw)
    v = rel / _scale(rel)[:, None, None]
    theta = -np.pi / 2 - np.arctan2(v[:, 9, 1], v[:, 9, 0])
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x, y = c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]
    return np.stack([x, y, v[..., 2]], axis=-1).reshape(len(raw), -1)


def mirror_raw(raw):
    """Lật gương landmark thô (x -> 1 - x): biến tay trái thành tay phải. Dùng khi train."""
    m = raw.copy()
    m[..., 0] = 1.0 - m[..., 0]
    return m


# (tên hiển thị, hàm đặc trưng, có lật gương khi train không)
ALPHABET_VARIANTS = [
    ("1. Không chuẩn hóa (toạ độ thô)", feat_raw, True),
    ("2. Chỉ trừ cổ tay", feat_translate, True),
    ("3. Trừ cổ tay + chia kích thước [ĐANG DÙNG]", feat_translate_scale, True),
    ("4. Như 3 nhưng KHÔNG lật gương", feat_translate_scale, False),
    ("5. Như 3 + xoay chuẩn hướng bàn tay", feat_rotate, True),
    ("6. Như 3 nhưng bỏ toạ độ z", feat_no_z, True),
]


def make_alphabet_model(name):
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=0))
    return RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)


def load_alphabet_raw():
    df = pd.read_csv(config.ALPHABET_CSV, encoding="utf-8")
    raw = df.drop(columns=["person", "label"]).to_numpy(np.float32).reshape(-1, 21, 3)
    return raw, df["label"].map(clean_label).to_numpy(), df["person"].astype(str).to_numpy()


def summarize_folds(per_acc, per_f1, yt, yp):
    a, f = mean_std(per_acc.values()), mean_std(per_f1.values())
    return {"accuracy_mean": a["mean"], "accuracy_std": a["std"], "macro_f1_mean": f["mean"], "macro_f1_std": f["std"],
            "pooled_accuracy": float(accuracy_score(yt, yp)),
            "pooled_macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "per_signer_accuracy": {k: round(v, 4) for k, v in per_acc.items()}}


def run_alphabet(models=("RandomForest",), stride=3):
    raw, y, persons = load_alphabet_raw()
    people = sorted(set(persons))
    print(f"[Chữ cái] {len(y)} frame, {len(people)} người {people}, dùng 1/{stride} số frame để train cho nhanh")
    rows = []
    for model_name in models:
        for name, fn, mirror in ALPHABET_VARIANTS:
            per_acc, per_f1, yt, yp = {}, {}, [], []
            for p in people:
                te = persons == p
                Rtr, ytr = raw[~te][::stride], y[~te][::stride]
                if mirror:
                    Rtr, ytr = np.concatenate([Rtr, mirror_raw(Rtr)]), np.concatenate([ytr, ytr])
                model = make_alphabet_model(model_name).fit(fn(Rtr), ytr)
                pred = model.predict(fn(raw[te]))
                per_acc[p] = accuracy_score(y[te], pred)
                per_f1[p] = f1_score(y[te], pred, average="macro", zero_division=0)
                yt += list(y[te]); yp += list(pred)
            r = {"model": model_name, "variant": name, **summarize_folds(per_acc, per_f1, yt, yp)}
            rows.append(r)
            print(f"  {model_name:13s} {name:50s} acc={r['accuracy_mean']:.3f}±{r['accuracy_std']:.3f}  "
                  f"macroF1={r['macro_f1_mean']:.3f}±{r['macro_f1_std']:.3f}")
    return rows


# =====================================================================================
# PHẦN 2: CỬ CHỈ. Mỗi "biến thể" là một tập con các đặc trưng của vector 156 chiều.
#   0:126 hình dạng tay | 126:130 vị trí cổ tay so với vai | 130:134 vị trí đầu ngón trỏ so với vai
#   134:138 vận tốc cổ tay | 138:142 vận tốc đầu ngón trỏ | 142:156 7 điểm thân trên (pose)
# =====================================================================================
def hands_only_features(s):
    """Đặc trưng CHỈ DÙNG BÀN TAY (không pose): hình dạng + vị trí/vận tốc theo toạ độ ảnh (tâm ảnh = 0)."""
    hands, hp = s["hands"], np.asarray(s["hand_present"], bool)
    T = len(hands)
    rel = hands - hands[:, :, 0:1, :]
    shape = (rel / hand_scale(hands)[..., None, None]) * hp[..., None, None]

    def pos(idx):
        return (hands[:, :, idx, :2] - 0.5) * hp[..., None]

    def vel(p):
        v = np.zeros_like(p)
        v[1:] = (p[1:] - p[:-1]) * (hp[1:] & hp[:-1])[..., None]
        return v
    w, t = pos(0), pos(8)
    return np.concatenate([shape.reshape(T, 126), w.reshape(T, 4), t.reshape(T, 4), vel(w).reshape(T, 4),
                           vel(t).reshape(T, 4)], axis=1).astype(np.float32)


GESTURE_VARIANTS = [
    ("1. Chỉ hình dạng bàn tay (không chuyển động)", lambda full, s: full[:, :126]),
    ("2. Tay + chuyển động, KHÔNG pose (toạ độ ảnh)", lambda full, s: hands_only_features(s)),
    ("3. Đầy đủ nhưng bỏ vận tốc", lambda full, s: np.delete(full, range(134, 142), axis=1)),
    ("4. Đầy đủ nhưng bỏ 7 điểm thân trên", lambda full, s: np.delete(full, range(142, 156), axis=1)),
    ("5. Đầy đủ: tay + pose + vận tốc [ĐANG DÙNG]", lambda full, s: full),
]


def run_gesture(arch="gru", epochs=40, hidden=96, layers=2, aug=3, seed=0):
    import torch
    from scripts import train_gesture as tg
    assert GESTURE_DIM == 156, "features.py đã đổi số chiều: cập nhật chỉ số cột trong ablation.py"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = tg.load_samples(config.GESTURE_DIR)
    classes = sorted({s["label"] for s in samples})
    c2i = {c: i for i, c in enumerate(classes)}
    persons = np.array([s["person"] for s in samples])
    people = sorted(set(persons))
    print(f"[Cử chỉ] {len(samples)} mẫu, {len(classes)} nhãn, {len(people)} người {people}, "
          f"{arch.upper()} {epochs} epoch, aug x{aug}, thiết bị {device}")
    acc = {name: {} for name, _ in GESTURE_VARIANTS}
    f1 = {name: {} for name, _ in GESTURE_VARIANTS}
    yts = {name: [] for name, _ in GESTURE_VARIANTS}
    yps = {name: [] for name, _ in GESTURE_VARIANTS}
    rng = np.random.default_rng(seed)
    for p in people:
        train = [s for s in samples if s["person"] != p]
        test = [s for s in samples if s["person"] == p]
        # dữ liệu tăng cường được tạo MỘT LẦN cho mỗi người test, các biến thể dùng chung -> so sánh công bằng
        train_aug = []
        for s in train:
            train_aug.append(s)
            train_aug += [tg.augment(s, rng) for _ in range(aug)]
        ytr = np.array([c2i[s["label"]] for s in train_aug])
        yte = np.array([c2i[s["label"]] for s in test])
        full_tr = [tg.featurize(s) for s in train_aug]
        full_te = [tg.featurize(s) for s in test]
        for name, fn in GESTURE_VARIANTS:
            Xtr = np.stack([fn(f, s) for f, s in zip(full_tr, train_aug)]).astype(np.float32)
            Xte = np.stack([fn(f, s) for f, s in zip(full_te, test)]).astype(np.float32)
            model, mean, std = tg.train_model(Xtr, ytr, arch, len(classes), epochs, hidden, layers, device, seed)
            pred = tg.predict(model, mean, std, Xte, device)
            acc[name][p] = accuracy_score(yte, pred)
            f1[name][p] = f1_score(yte, pred, average="macro", zero_division=0)
            yts[name] += list(yte); yps[name] += list(pred)
            print(f"  giữ lại người {p} | {name:50s} acc={acc[name][p]:.3f}")
    rows = []
    for name, _ in GESTURE_VARIANTS:
        r = {"model": arch.upper(), "variant": name, **summarize_folds(acc[name], f1[name], yts[name], yps[name])}
        rows.append(r)
        print(f"  {name:50s} acc={r['accuracy_mean']:.3f}±{r['accuracy_std']:.3f}  "
              f"macroF1={r['macro_f1_mean']:.3f}±{r['macro_f1_std']:.3f}")
    return rows


# =====================================================================================
def save_results(rows, tag):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.drop(columns=["per_signer_accuracy"]).round(4).to_csv(config.RESULTS_DIR / f"ablation_{tag}.csv",
                                                           index=False, encoding="utf-8-sig")
    with open(config.RESULTS_DIR / f"ablation_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(df) + 2))
    labels = [f"{r.model} | {r.variant}" if df["model"].nunique() > 1 else r.variant for r in df.itertuples()]
    ypos = np.arange(len(df))
    ax.barh(ypos - 0.2, df["accuracy_mean"], 0.4, xerr=df["accuracy_std"], label="Accuracy", capsize=3)
    ax.barh(ypos + 0.2, df["macro_f1_mean"], 0.4, xerr=df["macro_f1_std"], label="Macro-F1", capsize=3)
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("trung bình ± độ lệch chuẩn giữa các người (leave-one-signer-out)")
    ax.set_title(f"Ablation - {tag}"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / f"ablation_{tag}.png", dpi=150); plt.close(fig)
    print(f"Đã lưu results/ablation_{tag}.csv, .json, .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["alphabet", "gesture", "all"])
    ap.add_argument("--quick", action="store_true", help="chạy nhanh để thử (ít frame, ít epoch)")
    ap.add_argument("--models", nargs="+", default=["RandomForest"], choices=["RandomForest", "MLP"])
    ap.add_argument("--stride", type=int, default=3, help="chữ cái: chỉ dùng 1/stride số frame khi train")
    ap.add_argument("--arch", default="gru", choices=["gru", "lstm"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--aug", type=int, default=3)
    a = ap.parse_args()
    if a.part in ("alphabet", "all"):
        save_results(run_alphabet(tuple(a.models), stride=8 if a.quick else a.stride), "alphabet")
    if a.part in ("gesture", "all"):
        save_results(run_gesture(a.arch, epochs=8 if a.quick else a.epochs, aug=1 if a.quick else a.aug), "gesture")
