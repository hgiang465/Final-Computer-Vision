"""Kiểm tra TÌNH HUỐNG KHÔNG KÝ HIỆU: đếm số lần app tự nhận nhầm khi bạn KHÔNG ký gì.

Dùng qua sentence_app.py:
    python sentence_app.py --nosign 120 --scenario tay_nghi --person A     (test 120 giây)
    python sentence_app.py --summary                                      (xem bảng tổng hợp mọi lần test)
Mỗi lần test ghi thêm 1 dòng vào results/nosign_log.csv.
"""
import csv
import time

import numpy as np

from vsl import config

LOG_PATH = config.RESULTS_DIR / "nosign_log.csv"
COLUMNS = ["time", "person", "scenario", "seconds", "hand_visible_pct", "n_events", "n_letters", "n_words",
           "n_marks", "n_mode", "events_per_min", "latency_mean_ms", "latency_p95_ms", "events"]
SCENARIOS = {
    "tay_nghi": "tay đặt yên trong khung hình (không ký)",
    "khong_co_tay": "không có tay trong khung hình (ngồi làm việc khác)",
    "tay_tu_do": "tay cử động tự do: gãi đầu, vuốt tóc, cầm cốc, gõ bàn...",
    "noi_chuyen": "vừa nói chuyện vừa cử động tay tự nhiên",
    "hinh_tay_la": "làm các hình tay/cử động KHÔNG thuộc bộ ký hiệu",
}


class NoSignTest:
    def __init__(self, seconds, scenario, person, prep_seconds=5.0):
        self.seconds, self.scenario, self.person, self.prep = seconds, scenario, person, prep_seconds
        self.t0 = None            # thời điểm frame đầu tiên
        self.now = 0.0
        self.events, self.frames, self.hand_frames, self.lat = [], 0, 0, []
        self.finished = False

    @property
    def started(self):
        return self.t0 is not None and (self.now - self.t0) >= self.prep

    def tick(self, now, hand_visible, latency_ms):
        if self.t0 is None:
            self.t0 = now
        self.now = now
        if not self.started:
            return
        self.frames += 1
        self.hand_frames += int(hand_visible)
        self.lat.append(latency_ms)
        if now - self.t0 >= self.prep + self.seconds:
            self.finished = True

    def log(self, kind, token):
        """Ghi 1 sự kiện app TỰ nhận (chu_cai, chu_so, tu, dau, che_do). Trong test này mọi sự kiện đều là nhận nhầm."""
        if self.started and not self.finished:
            self.events.append((round(self.now - self.t0 - self.prep, 1), kind, str(token)))

    def count(self):
        return len(self.events)

    def status(self):
        el = self.now - self.t0 if self.t0 is not None else 0.0
        if el < self.prep:
            return f"CHUẨN BỊ ({self.prep - el:.0f}s): kịch bản '{self.scenario}' - sắp bắt đầu, KHÔNG ký hiệu"
        left = max(0.0, self.prep + self.seconds - el)
        return (f"TEST KHÔNG KÝ HIỆU [{self.scenario}]  còn {int(left // 60):02d}:{int(left % 60):02d}   "
                f"app nhận nhầm: {len(self.events)} lần")

    def save(self):
        kinds = [k for _, k, _ in self.events]
        actual = max(1.0, min(float(self.seconds), self.now - self.t0 - self.prep))   # nếu thoát sớm thì tính theo thời gian thật
        minutes = actual / 60.0
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "person": self.person, "scenario": self.scenario,
            "seconds": round(actual, 1),
            "hand_visible_pct": round(100.0 * self.hand_frames / max(self.frames, 1), 1),
            "n_events": len(self.events),
            "n_letters": kinds.count("chu_cai") + kinds.count("chu_so"), "n_words": kinds.count("tu"),
            "n_marks": kinds.count("dau"), "n_mode": kinds.count("che_do"),
            "events_per_min": round(len(self.events) / minutes, 2),
            "latency_mean_ms": round(float(np.mean(self.lat)), 2) if self.lat else "",
            "latency_p95_ms": round(float(np.percentile(self.lat, 95)), 2) if self.lat else "",
            "events": ";".join(f"{t}s:{k}:{tok}" for t, k, tok in self.events),
        }
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        new = not LOG_PATH.exists()
        with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"\n=== KẾT QUẢ TEST KHÔNG KÝ HIỆU ({self.scenario}, người {self.person}, {actual:.0f}s) ===")
        print(f"Tay xuất hiện trong {row['hand_visible_pct']}% thời gian | app nhận nhầm {row['n_events']} lần "
              f"= {row['events_per_min']} lần/phút")
        print(f"  chữ/số: {row['n_letters']} | từ: {row['n_words']} | dấu: {row['n_marks']} | đổi chế độ: {row['n_mode']}")
        if self.events:
            print("  chi tiết:", row["events"])
        print(f"Đã ghi vào {LOG_PATH}")
        return row


def print_summary():
    import pandas as pd
    if not LOG_PATH.exists():
        print("Chưa có kết quả nào. Hãy chạy: python sentence_app.py --nosign 120 --scenario tay_nghi --person A")
        return
    df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    g = df.groupby("scenario").agg(so_lan_test=("seconds", "size"), tong_phut=("seconds", lambda s: s.sum() / 60),
                                   tay_xuat_hien_pct=("hand_visible_pct", "mean"), tong_nham=("n_events", "sum"),
                                   chu_so=("n_letters", "sum"), tu=("n_words", "sum"), dau=("n_marks", "sum"),
                                   che_do=("n_mode", "sum"), do_tre_tb_ms=("latency_mean_ms", "mean"))
    g["nham_moi_phut"] = g["tong_nham"] / g["tong_phut"]
    g = g.round(2)
    print(g.to_string())
    total_min = df["seconds"].sum() / 60
    print(f"\nTỔNG: {len(df)} lần test, {total_min:.1f} phút, {int(df['n_events'].sum())} lần nhận nhầm "
          f"= {df['n_events'].sum() / max(total_min, 1e-9):.2f} lần/phút")
    out = config.RESULTS_DIR / "nosign_summary.csv"
    g.to_csv(out, encoding="utf-8-sig")
    print(f"Đã lưu {out}")
