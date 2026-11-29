"""Hàm báo cáo dùng chung: chỉ số từng lớp, các cặp nhầm lẫn nhiều nhất, trung bình ± độ lệch chuẩn giữa các người."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def per_class_table(y_true, y_pred, classes):
    """Precision / recall / F1 / số mẫu cho TỪNG lớp. Dùng để biết lớp nào yếu."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return [{"label": str(c), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
             "support": int(s[i])} for i, c in enumerate(classes)]


def top_confusions(y_true, y_pred, classes, k=10):
    """Các cặp (thật -> đoán) bị nhầm nhiều nhất. Dùng cho phần Discussion."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    totals = cm.sum(axis=1)
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0 and totals[i] > 0:
                pairs.append((str(classes[i]), str(classes[j]), int(cm[i, j]), float(cm[i, j] / totals[i])))
    pairs.sort(key=lambda t: -t[2])
    return [{"true": a, "predicted": b, "count": n, "rate_of_true_class": r} for a, b, n, r in pairs[:k]]


def mean_std(values):
    """Trung bình ± độ lệch chuẩn (giữa các người ký hiệu). Dùng để báo cáo "0.89 ± 0.03"."""
    v = np.asarray(list(values), dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
