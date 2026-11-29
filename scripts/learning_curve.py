"""ĐƯỜNG CONG HỌC: trả lời "đã đủ dữ liệu chưa, có cần thu thêm không?" bằng số liệu thay vì phỏng đoán.

    python -m scripts.learning_curve alphabet         # chữ cái
    python -m scripts.learning_curve gesture          # cử chỉ (cần PyTorch, chạy lâu hơn)
    Tuỳ chọn: --quick (chạy nhanh để thử)   --repeats 2   --ks 1 3 5 (cử chỉ: số người dùng để train)

Cách làm: train với ÍT dữ liệu hơn rồi tăng dần, luôn test trên người CHƯA từng thấy.
  Đồ thị 1 - accuracy theo SỐ NGƯỜI dùng để train.
  Đồ thị 2 - (chữ cái) accuracy theo SỐ FRAME mỗi nhãn mỗi người.
Cách đọc: nếu đường đã gần phẳng (thêm dữ liệu chỉ tăng < ~1 điểm %) thì ĐỦ; nếu còn dốc lên thì nên thu thêm.
Kết quả: results/learning_curve_<...>.csv / .png
"""
import argparse
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from vsl import config
from scripts.train_alphabet import load_data, make_models, with_mirror

FLAT_GAIN = 0.01          # thêm 1 bước dữ liệu mà accuracy tăng < 1 điểm % thì coi là gần phẳng


def verdict(df, xcol, what):
    g = df.groupby(xcol)["accuracy"].mean().sort_index()
    if len(g) < 2:
        return
    gain = g.iloc[-1] - g.iloc[-2]
    xs = list(g.index)
    print(f"  -> {what}: từ {xs[-2]} lên {xs[-1]} tăng {gain * 100:+.1f} điểm % (accuracy {g.iloc[-2]:.3f} -> {g.iloc[-1]:.3f}). "
          + ("Đường cong GẦN PHẲNG: thêm dữ liệu loại này ít giúp ích." if gain < FLAT_GAIN
             else "Đường cong CÒN TĂNG: nên thu thêm."))


def plot(dfs, path, title):
    fig, axes = plt.subplots(1, len(dfs), figsize=(5.5 * len(dfs), 4), squeeze=False)
    for ax, (df, xcol, xlabel) in zip(axes[0], dfs):
        g = df.groupby(xcol)["accuracy"].agg(["mean", "std"]).fillna(0)
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3)
        ax.set_xlabel(xlabel); ax.set_ylabel("accuracy trên người chưa thấy"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def alphabet_curves(repeats, quick):
    X, y, persons = load_data(config.ALPHABET_CSV)
    people = sorted(set(persons))
    rng = np.random.default_rng(0)
    step = 4 if quick else 2                    # các frame liên tiếp gần như giống nhau, dùng 1/step để train cho nhanh
    print(f"[Chữ cái] {len(people)} người {people}, {len(y)} frame")

    def fit_eval(tr_mask, te_mask):
        Xt, yt = with_mirror(X[tr_mask][::step], y[tr_mask][::step], True)
        m = make_models()["RandomForest"].set_params(n_estimators=100).fit(Xt, yt)
        pr = m.predict(X[te_mask])
        return accuracy_score(y[te_mask], pr), f1_score(y[te_mask], pr, average="macro", zero_division=0)

    rows = []
    for k in range(1, len(people)):
        for te in people:
            others = [p for p in people if p != te]
            combos = list(itertools.combinations(others, k))
            for idx in rng.permutation(len(combos))[:repeats]:
                a, f = fit_eval(np.isin(persons, combos[idx]), persons == te)
                rows.append({"so_nguoi_train": k, "nguoi_test": te, "accuracy": a, "macro_f1": f})
        print(f"  {k} người train: accuracy trung bình {np.mean([r['accuracy'] for r in rows if r['so_nguoi_train'] == k]):.3f}")
    df1 = pd.DataFrame(rows)

    rows = []
    for f_per in (10, 25, 50, 100, 150, 250):
        for te in people:
            keep = np.zeros(len(y), bool)
            for p in people:
                if p == te:
                    continue
                for lab in np.unique(y):
                    idx = np.where((persons == p) & (y == lab))[0]
                    if len(idx):
                        keep[idx[np.linspace(0, len(idx) - 1, min(f_per, len(idx))).astype(int)]] = True
            Xt, yt = with_mirror(X[keep], y[keep], True)
            m = make_models()["RandomForest"].set_params(n_estimators=100).fit(Xt, yt)
            rows.append({"frame_moi_nhan_moi_nguoi": f_per, "nguoi_test": te,
                         "accuracy": accuracy_score(y[persons == te], m.predict(X[persons == te]))})
        print(f"  {f_per} frame/nhãn/người: accuracy trung bình "
              f"{np.mean([r['accuracy'] for r in rows if r['frame_moi_nhan_moi_nguoi'] == f_per]):.3f}")
    df2 = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df1.round(4).to_csv(config.RESULTS_DIR / "learning_curve_alphabet_signers.csv", index=False)
    df2.round(4).to_csv(config.RESULTS_DIR / "learning_curve_alphabet_frames.csv", index=False)
    plot([(df1, "so_nguoi_train", "số người dùng để train"),
          (df2, "frame_moi_nhan_moi_nguoi", "số frame mỗi nhãn mỗi người")],
         config.RESULTS_DIR / "learning_curve_alphabet.png", "Đường cong học - chữ cái")
    print("\nKẾT LUẬN:")
    verdict(df1, "so_nguoi_train", "số người")
    verdict(df2, "frame_moi_nhan_moi_nguoi", "số frame mỗi nhãn")
    print("Đã lưu results/learning_curve_alphabet_*.csv và .png")


def gesture_curves(ks, repeats, epochs, aug, hidden=96, layers=2, arch="gru"):
    import torch
    from scripts import train_gesture as tg
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = tg.load_samples(config.GESTURE_DIR)
    classes = sorted({s["label"] for s in samples})
    c2i = {c: i for i, c in enumerate(classes)}
    people = sorted({s["person"] for s in samples})
    ks = [k for k in ks if 1 <= k < len(people)] or [1]
    rng = np.random.default_rng(0)
    print(f"[Cử chỉ] {len(samples)} mẫu, {len(classes)} nhãn, {len(people)} người {people}; k = {ks}")
    rows = []
    for k in ks:
        for te in people:
            others = [p for p in people if p != te]
            combos = list(itertools.combinations(others, k))
            for idx in rng.permutation(len(combos))[:repeats]:
                train = [s for s in samples if s["person"] in combos[idx]]
                test = [s for s in samples if s["person"] == te]
                Xtr, ytr = tg.build_xy(train, c2i, aug, rng)
                Xte, yte = tg.build_xy(test, c2i, 0, rng)
                model, mean, std = tg.train_model(Xtr, ytr, arch, len(classes), epochs, hidden, layers, device)
                pr = tg.predict(model, mean, std, Xte, device)
                rows.append({"so_nguoi_train": k, "nguoi_test": te, "accuracy": accuracy_score(yte, pr),
                             "macro_f1": f1_score(yte, pr, average="macro", zero_division=0)})
        print(f"  {k} người train: accuracy trung bình {np.mean([r['accuracy'] for r in rows if r['so_nguoi_train'] == k]):.3f}")
    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(config.RESULTS_DIR / "learning_curve_gesture_signers.csv", index=False)
    plot([(df, "so_nguoi_train", "số người dùng để train")], config.RESULTS_DIR / "learning_curve_gesture.png",
         "Đường cong học - cử chỉ")
    print("\nKẾT LUẬN:")
    verdict(df, "so_nguoi_train", "số người")
    print("Đã lưu results/learning_curve_gesture_signers.csv và .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["alphabet", "gesture"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=2, help="số cách chọn nhóm người train cho mỗi mức")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5], help="(cử chỉ) các mức số người dùng để train")
    a = ap.parse_args()
    if a.part == "alphabet":
        alphabet_curves(1 if a.quick else a.repeats, a.quick)
    else:
        gesture_curves(a.ks, 1 if a.quick else min(a.repeats, 1), epochs=8 if a.quick else 40, aug=1 if a.quick else 3)
