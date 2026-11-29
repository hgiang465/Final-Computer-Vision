import argparse
import json
import re
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vsl import config
from vsl.features import hand_vector, load_labels
from vsl.reporting import mean_std


def make_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1),
        "MLP": make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=0)),
    }


def clean_label(label):
    """'DAU_MU(Â Ê Ô)' -> 'DAU_MU' để app nhận ra dấu. Nhãn khác giữ nguyên."""
    return re.sub(r"^(DAU_[A-Z]+)\s*\(.*\)$", r"\1", str(label).strip())


def mirror_vectors(X):
    """Lật gương vector: đảo dấu toạ độ x của mọi điểm. Tay trái <-> tay phải."""
    M = X.reshape(len(X), 21, 3).copy()
    M[..., 0] *= -1
    return M.reshape(len(X), -1)


def with_mirror(X, y, mirror):
    """Dữ liệu dùng để TRAIN: gốc + (nếu bật) bản lật gương. Dữ liệu TEST luôn để nguyên."""
    if not mirror:
        return X, y
    return np.vstack([X, mirror_vectors(X)]), np.concatenate([y, y])


def load_data(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8")
    raw = df.drop(columns=["person", "label"]).to_numpy(dtype=np.float32)
    X = np.stack([hand_vector(r.reshape(21, 3)) for r in raw])
    return X, df["label"].map(clean_label).to_numpy(), df["person"].astype(str).to_numpy()


def metrics_of(y_true, y_pred):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def mode_predictions(model, Xte, yte):
    """Dự đoán KHI BIẾT chế độ SỐ/CHỮ: mẫu thật là chữ số thì chỉ chọn trong các chữ số, ngược lại chỉ chọn trong
    nhãn không phải chữ số ("idle" được phép ở cả hai). Giống cách app hoạt động; giúp tách các cặp hình tay giống
    hệt nhau như 2 và V. Trả về None nếu dữ liệu chưa có chữ số."""
    classes = np.array(model.classes_)
    is_digit = np.array([str(c).isdigit() for c in classes])
    if not is_digit.any():
        return None
    idle = classes == config.IDLE_LABEL
    true_digit = np.array([str(v).isdigit() for v in yte])
    mask = np.where(true_digit[:, None], is_digit[None, :] | idle[None, :], ~is_digit[None, :])
    return classes[(model.predict_proba(Xte) * mask).argmax(1)]


def leave_one_signer_out(name, X, y, persons, mirror):
    """Lần lượt giữ 1 người làm tập test (model chưa từng thấy người đó). Trả về (số liệu, y_true, y_pred)."""
    yt, yp, per, ymt, ymp = [], [], {}, [], []
    for p in sorted(set(persons)):
        te = persons == p
        if len(set(y[~te])) < 2:
            continue
        Xtr, ytr = with_mirror(X[~te], y[~te], mirror)
        model = make_models()[name].fit(Xtr, ytr)
        pr = model.predict(X[te])
        per[p] = float(accuracy_score(y[te], pr))
        yt += list(y[te]); yp += list(pr)
        pm = mode_predictions(model, X[te], y[te])
        if pm is not None:
            ymt += list(y[te]); ymp += list(pm)
    out = {**metrics_of(yt, yp), "per_signer_accuracy": per}
    if ymt:
        out["accuracy_given_mode"] = float(accuracy_score(ymt, ymp))      # khi biết đang ở chế độ SỐ hay CHỮ
    return out, yt, yp


def evaluate_signer_folds(name, X, y, persons, eval_signers, mirror, excluded_signer=None):
    yt, yp, per, per_f1, ymt, ymp = [], [], {}, {}, [], []
    for signer in eval_signers:
        train_mask = persons != signer
        if excluded_signer is not None:
            train_mask &= persons != excluded_signer
        eval_mask = persons == signer
        if len(np.unique(y[train_mask])) < 2:
            excluded = f" (test signer {excluded_signer})" if excluded_signer else ""
            raise ValueError(f"Không đủ nhãn để train fold validation signer {signer}{excluded}.")
        Xtr, ytr = with_mirror(X[train_mask], y[train_mask], mirror)
        model = make_models()[name].fit(Xtr, ytr)
        pred = model.predict(X[eval_mask])
        yt.extend(y[eval_mask].tolist())
        yp.extend(pred.tolist())
        per[signer] = float(accuracy_score(y[eval_mask], pred))
        per_f1[signer] = float(f1_score(y[eval_mask], pred, average="macro", zero_division=0))
        mode_pred = mode_predictions(model, X[eval_mask], y[eval_mask])
        if mode_pred is not None:
            ymt.extend(y[eval_mask].tolist())
            ymp.extend(mode_pred.tolist())
    report = {**metrics_of(yt, yp), "per_signer_accuracy": per, "per_signer_macro_f1": per_f1,
              "signer_mean_std": {"accuracy": mean_std(per.values()), "macro_f1": mean_std(per_f1.values())}}
    if ymt:
        report["accuracy_given_mode"] = float(accuracy_score(ymt, ymp))
    return report, yt, yp


def nested_leave_one_signer_out(X, y, persons, mirror, model_names):
    people = sorted(set(persons))
    if len(people) < 3:
        raise ValueError("Nested LOSO cần ít nhất 3 người để tách train, validation và test theo signer.")

    signer_order = np.random.default_rng(0).permutation(people).tolist()
    validation_for_test = {
        test_signer: signer_order[(i + 1) % len(signer_order)]
        for i, test_signer in enumerate(signer_order)
    }
    yt, yp, per, per_f1, ymt, ymp = [], [], {}, {}, [], []
    selected_by_test_signer, validation_scores_by_test_signer = {}, {}
    for test_signer in signer_order:
        validation_signer = validation_for_test[test_signer]
        validation_reports = {
            name: evaluate_signer_folds(
                name, X, y, persons, [validation_signer], mirror, excluded_signer=test_signer
            )[0]
            for name in model_names
        }
        scores = {
            name: validation_reports[name]["macro_f1"]
            for name in model_names
        }
        selected = max(model_names, key=scores.get)
        selected_by_test_signer[test_signer] = selected
        validation_scores_by_test_signer[test_signer] = scores

        train_mask = persons != test_signer
        if len(np.unique(y[train_mask])) < 2:
            raise ValueError(f"Không đủ nhãn để train outer fold test signer {test_signer}.")
        Xtr, ytr = with_mirror(X[train_mask], y[train_mask], mirror)
        model = make_models()[selected].fit(Xtr, ytr)
        test_mask = persons == test_signer
        pred = model.predict(X[test_mask])
        yt.extend(y[test_mask].tolist())
        yp.extend(pred.tolist())
        per[test_signer] = float(accuracy_score(y[test_mask], pred))
        per_f1[test_signer] = float(f1_score(y[test_mask], pred, average="macro", zero_division=0))
        mode_pred = mode_predictions(model, X[test_mask], y[test_mask])
        if mode_pred is not None:
            ymt.extend(y[test_mask].tolist())
            ymp.extend(mode_pred.tolist())

    report = {**metrics_of(yt, yp), "per_signer_accuracy": per, "per_signer_macro_f1": per_f1,
              "signer_mean_std": {"accuracy": mean_std(per.values()), "macro_f1": mean_std(per_f1.values())},
              "selected_model_per_test_signer": selected_by_test_signer,
              "validation_signer_per_test_signer": validation_for_test,
              "validation_macro_f1_per_test_signer": validation_scores_by_test_signer}
    if ymt:
        report["accuracy_given_mode"] = float(accuracy_score(ymt, ymp))
    return report, yt, yp


def run(csv_path=None, models_dir=None, results_dir=None, mirror=True, compare=False):
    csv_path = csv_path or config.ALPHABET_CSV
    models_dir = models_dir or config.MODELS_DIR
    results_dir = results_dir or config.RESULTS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y, persons = load_data(csv_path)
    order = [l for l in load_labels(config.LABELS_ALPHABET) if l in set(y)]
    classes = order + sorted(set(y) - set(order))
    people = sorted(set(persons))
    print(f"{len(y)} frame | {len(classes)} nhãn | người thu: {people} | lật gương khi train: {mirror}")
    if len(people) < 3:
        raise ValueError("Nested LOSO cần ít nhất 3 người để tách train, validation và test theo signer.")

    report = {"n_frames": int(len(y)), "classes": classes, "signers": people, "mirror_augmentation": mirror,
              "evaluation": "nested_leave_one_signer_out", "models": {}}
    model_names = list(make_models())
    nested, yt, yp = nested_leave_one_signer_out(X, y, persons, mirror, model_names)
    report["nested_loso"] = nested
    print(f"\nNested LOSO acc={nested['accuracy']:.3f} macroF1={nested['macro_f1']:.3f}")
    signer_accuracy = nested["signer_mean_std"]["accuracy"]
    print(f"Trung bình accuracy theo signer: {signer_accuracy['mean']:.3f} "
          f"± {signer_accuracy['std']:.3f}")
    for signer, selected in nested["selected_model_per_test_signer"].items():
        val_signer = nested["validation_signer_per_test_signer"][signer]
        train_signers = sorted(set(people) - {val_signer, signer})
        print(f"  train ({len(train_signers)}): {train_signers} | validation: {val_signer} | "
              f"test: {signer} | model: {selected}")

    if compare:
        nested_other, _, _ = nested_leave_one_signer_out(X, y, persons, not mirror, model_names)
        key = "nested_loso_no_mirror" if mirror else "nested_loso_with_mirror"
        report[key] = nested_other
        print(f"Nested LOSO [{'không lật gương' if mirror else 'có lật gương'}]: "
              f"acc={nested_other['accuracy']:.3f} macroF1={nested_other['macro_f1']:.3f}")

    validation_scores = {}
    for name in model_names:
        validation, _, _ = evaluate_signer_folds(name, X, y, persons, people, mirror)
        validation_scores[name] = validation["signer_mean_std"]["macro_f1"]["mean"]
        report["models"][name] = {"validation_loso": validation}
        print(f"{name}: validation LOSO macroF1={validation_scores[name]:.3f}")

    best_name = max(model_names, key=validation_scores.get)
    print(f"\nMô hình chọn để train cuối: {best_name} "
          f"(validation LOSO macro-F1 {validation_scores[best_name]:.3f})")
    for name in model_names:
        m_full = make_models()[name].fit(*with_mirror(X, y, mirror))
        t = time.perf_counter()
        for i in range(200):
            m_full.predict_proba(X[i % len(X)][None])
        report["models"][name]["latency_ms_per_prediction"] = float(
            (time.perf_counter() - t) / 200 * 1000
        )

    cm = confusion_matrix(yt, yp, labels=classes)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.45), max(5, n * 0.45)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title("Nested LOSO confusion matrix")
    fig.tight_layout(); fig.savefig(results_dir / "alphabet_confusion.png", dpi=150); plt.close(fig)

    final = make_models()[best_name].fit(*with_mirror(X, y, mirror))
    joblib.dump({"model": final, "classes": list(final.classes_), "name": best_name,
                 "mirror_augmentation": mirror}, models_dir / "alphabet_model.joblib")
    report["best_model"] = best_name
    with open(results_dir / "alphabet_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Đã lưu models/alphabet_model.joblib, results/alphabet_metrics.json, results/alphabet_confusion.png")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mirror", action="store_true", help="tắt lật gương (chỉ để so sánh)")
    ap.add_argument("--compare", action="store_true", help="đánh giá cả có và không lật gương")
    a = ap.parse_args()
    run(mirror=not a.no_mirror, compare=a.compare)