import glob
import math

import numpy as np
import pandas as pd

from vsl import config
from vsl.features import load_labels
from scripts.train_alphabet import clean_label

MIN_FRACTION = 0.8        # coi là "thiếu" nếu chưa đạt 80% mục tiêu
MAX_LINES = 15            # mỗi nhóm lỗi chỉ in tối đa ngần này dòng


def show(title, items):
    if not items:
        print(f"  OK  {title}")
        return
    print(f"  !!  {title}  ({len(items)})")
    for it in items[:MAX_LINES]:
        print("        -", it)
    if len(items) > MAX_LINES:
        print(f"        ... và {len(items) - MAX_LINES} dòng nữa (xem file CSV)")


def check_alphabet():
    print("\n=== CHỮ CÁI (alphabet.csv) ===")
    if not config.ALPHABET_CSV.exists():
        print("  Chưa có data/alphabet.csv")
        return set()
    df = pd.read_csv(config.ALPHABET_CSV, encoding="utf-8")
    df["label"] = df["label"].map(clean_label)
    persons = sorted(df["person"].astype(str).unique())
    labels = sorted(df["label"].unique())
    wanted = load_labels(config.LABELS_ALPHABET)
    table = df.groupby(["label", "person"]).size().unstack(fill_value=0)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "data_check_alphabet.csv", encoding="utf-8-sig")
    target = config.ALPHABET_SAMPLES_PER_LABEL
    print(f"  {len(persons)} người {persons} | {len(labels)} nhãn | {len(df)} frame | mục tiêu {target} frame/nhãn/người")
    short = [f"người {p} - nhãn {l}: {int(table.loc[l, p])}/{target} frame"
             for l in table.index for p in table.columns if table.loc[l, p] < MIN_FRACTION * target]
    show("mỗi người đủ frame cho mọi nhãn", short)
    show("nhãn trong labels_alphabet.txt đều có dữ liệu", [l for l in wanted if l not in labels])
    show("không có nhãn lạ (sai chính tả / thừa)", [l for l in labels if l not in wanted])
    raw = df.drop(columns=["person", "label"]).to_numpy(np.float32)
    bad = int(np.isnan(raw).any(axis=1).sum() + (np.abs(raw).sum(axis=1) < 1e-6).sum())
    show("không có dòng lỗi (NaN hoặc toàn số 0)", [f"{bad} dòng"] if bad else [])
    if len(persons) < 5:
        print(f"  !!  mới có {len(persons)} người, nên có ít nhất 5-6 người để đánh giá signer-independent")
    return set(persons)


def check_gesture():
    print("\n=== CỬ CHỈ VÀ DẤU (data/gesture) ===")
    files = sorted(glob.glob(str(config.GESTURE_DIR / "*" / "*.npz")))
    if not files:
        print("  Chưa có dữ liệu trong data/gesture")
        return set()
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        rows.append({"file": f, "label": str(z["label"]), "person": str(z["person"]), "frames": int(z["hands"].shape[0]),
                     "hand_pct": float(z["hand_present"].any(axis=1).mean()), "pose_pct": float(z["pose_present"].mean())})
    df = pd.DataFrame(rows)
    persons = sorted(df["person"].unique())
    table = df.groupby(["label", "person"]).size().unstack(fill_value=0)
    table["TỔNG"] = table.sum(axis=1)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "data_check_gesture.csv", encoding="utf-8-sig")
    target = config.GESTURE_SAMPLES_TARGET
    per_person = max(3, math.ceil(target / max(len(persons), 1) * 0.6))
    wanted = load_labels(config.LABELS_GESTURE)
    print(f"  {len(persons)} người {persons} | {df['label'].nunique()} nhãn | {len(df)} mẫu | mục tiêu {target} mẫu/nhãn (cộng mọi người)")
    show(f"mỗi nhãn đủ {target} mẫu", [f"{l}: {int(table.loc[l, 'TỔNG'])}/{target}" for l in table.index
                                       if table.loc[l, "TỔNG"] < MIN_FRACTION * target])
    show(f"mỗi người có ít nhất {per_person} mẫu cho mỗi nhãn",
         [f"người {p} - nhãn {l}: {int(table.loc[l, p])}" for l in table.index for p in persons
          if table.loc[l, p] < per_person])
    show("nhãn trong labels_gesture.txt đều có dữ liệu", [l for l in wanted if l not in set(df["label"])])
    show("không có nhãn lạ", [l for l in df["label"].unique() if l not in wanted])
    nonidle = df[df["label"] != config.IDLE_LABEL]
    show("mẫu có tay trong >= 50% số frame", [f"{r.label}/{r.person}: {r.hand_pct:.0%} ({r.file.split('/')[-1]})"
                                              for r in nonidle.itertuples() if r.hand_pct < 0.5])
    show("mẫu thấy vai/thân trong >= 70% số frame", [f"{r.label}/{r.person}: {r.pose_pct:.0%}"
                                                  for r in df.itertuples() if r.pose_pct < 0.7])
    show(f"mọi mẫu đủ {config.SEQ_LEN} frame", [r.file for r in df.itertuples() if r.frames != config.SEQ_LEN])
    if len(persons) < 5:
        print(f"  !!  mới có {len(persons)} người, nên có ít nhất 5-6 người")
    return set(persons)


if __name__ == "__main__":
    a = check_alphabet()
    g = check_gesture()
    if a and g and a != g:
        print(f"\n!! Danh sách người khác nhau giữa chữ cái {sorted(a)} và cử chỉ {sorted(g)}. "
              f"Người nào thiếu một phần sẽ làm kết quả leave-one-signer-out lệch.")
    print("\nĐã lưu bảng đầy đủ: results/data_check_alphabet.csv, results/data_check_gesture.csv")
