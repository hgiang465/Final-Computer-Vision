import argparse
import collections
import json
import time

import cv2
import numpy as np

from vsl import config
from vsl import config_sentence as cs
from vsl.features import hand_scale, main_hand
from vsl.nosign import SCENARIOS, NoSignTest, print_summary
from vsl.landmark_extractor import LandmarkExtractor, draw_landmarks, open_camera
from vsl.predictors import AlphabetPredictor
from vsl.ui import draw_texts
from vsl.vietnamese import MARK_NAMES, SentenceBuilder, is_mark

def summarize_latency(lat):
    out = {}
    for mode, v in lat.items():
        if len(v) > 10:
            a = np.array(v)
            out[mode] = {"frames": int(len(a)), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
                         "p95_ms": float(np.percentile(a, 95)), "fps_pipeline": float(1000 / a.mean())}
    return out


# Chế độ SỐ / CHỮ: cứ ký "MODE_SO" (cử chỉ) hoặc bấm phím n để vào chế độ SỐ, "MODE_CHU" hoặc n lần nữa để về CHỮ.
MODE_NUMBER_TOKEN, MODE_LETTER_TOKEN = "MODE_SO", "MODE_CHU"

STATE_TEXT = {"none": "không thấy tay", "settling": "chờ tay ổn định",
              "still": "đứng yên (đọc CHỮ CÁI)", "moving": "đang di chuyển (đọc CỬ CHỈ/DẤU)"}


class MotionTracker:
    """Đo mức chuyển động của bàn tay: độ dịch trung bình của 21 điểm giữa 2 frame, chia cho kích thước bàn tay."""

    def __init__(self, hi, lo, still_frames):
        self.hi, self.lo, self.still_frames = hi, lo, still_frames
        self.reset()

    def reset(self):
        self.prev = self.prev_present = None
        self.ema, self.state, self.still_count = 0.0, "none", 0

    def update(self, fl):
        if not fl.hand_present.any():
            self.reset()
            return 0.0, "none"
        vals = []
        if self.prev is not None:
            for s in (0, 1):
                if fl.hand_present[s] and self.prev_present[s]:
                    d = np.linalg.norm(fl.hands[s][:, :2] - self.prev[s][:, :2], axis=1).mean()
                    vals.append(float(d / hand_scale(fl.hands[s])))
        self.prev, self.prev_present = fl.hands.copy(), fl.hand_present.copy()
        v = min(max(vals), 0.25) if vals else 0.0   # chặn các cú nhảy lớn (đổi hình tay) để không kéo dài "đang di chuyển"
        self.ema = 0.6 * self.ema + 0.4 * v
        if self.ema > self.hi:
            self.state, self.still_count = "moving", 0
        elif self.ema < self.lo:
            self.still_count += 1
            if self.still_count >= self.still_frames:
                self.state = "still"
            elif self.state == "none":
                self.state = "settling"
        else:                                  # vùng trễ giữa lo và hi: giữ trạng thái cũ
            if self.state == "none":
                self.state = "settling"
            if self.state != "still":
                self.still_count = 0
        return self.ema, self.state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nosign", type=int, default=0, metavar="GIÂY", help="chạy test không ký hiệu trong ngần này giây")
    ap.add_argument("--scenario", default="tay_nghi", choices=sorted(SCENARIOS), help="kịch bản của test")
    ap.add_argument("--person", default="?", help="mã người thực hiện test")
    ap.add_argument("--summary", action="store_true", help="in bảng tổng hợp các lần test rồi thoát")
    args, _ = ap.parse_known_args()
    if args.summary:
        print_summary()
        return
    test = NoSignTest(args.nosign, args.scenario, args.person) if args.nosign > 0 else None
    if test:
        print(f"TEST KHÔNG KÝ HIỆU: {SCENARIOS[args.scenario]}. Có 5 giây chuẩn bị, sau đó {args.nosign} giây đo. "
              f"KHÔNG ký hiệu gì cả.")

    alpha = AlphabetPredictor() if config.ALPHABET_MODEL.exists() else None
    gest = None
    if config.GESTURE_MODEL.exists():
        try:
            from vsl.predictors import GesturePredictor
            gest = GesturePredictor()
        except ImportError:
            print("Chưa cài PyTorch nên không dùng được cử chỉ/dấu thanh (pip install torch).")
    if alpha is None and gest is None:
        raise SystemExit("Chưa có model nào. Hãy train_alphabet.py và train_gesture.py trước.")
    if gest is not None and not any(c.startswith("DAU_") for c in gest.classes):
        print("LƯU Ý: model cử chỉ chưa có nhãn DAU_SAC/DAU_HUYEN/... nên chưa ghép được dấu thanh.")

    extractor = LandmarkExtractor(use_pose=gest is not None)
    cap = open_camera()
    tracker = MotionTracker(cs.MOVE_HI, cs.MOVE_LO, cs.STILL_FRAMES)
    builder = SentenceBuilder()

    recent = collections.deque(maxlen=config.ALPHABET_VOTE_WINDOW)
    stable_label, stable_count, last_committed = None, 0, None
    buf = collections.deque()
    preds = collections.deque(maxlen=config.GESTURE_CONFIRM)
    frame_i, cooldown_until, need_still, none_since, letters_blocked_until = 0, 0.0, False, None, 0.0
    number_mode = False                      # False = đọc CHỮ CÁI, True = đọc CHỮ SỐ
    lat, fps, t_prev = [], 0.0, time.perf_counter()
    note, note_until, cur, cur_until = "", 0.0, None, 0.0

    def say(msg, secs=3.0):
        nonlocal note, note_until
        note, note_until = msg, time.time() + secs

    def log_event(kind, token):
        """Ghi 1 sự kiện app tự nhận (chỉ có tác dụng khi đang chạy --nosign)."""
        if test:
            test.log(kind, token)

    def set_mode(on, announce=True):
        """Đổi chế độ SỐ/CHỮ. Vào chế độ SỐ thì kết thúc từ đang đánh vần (số là một từ riêng)."""
        nonlocal number_mode, stable_label, stable_count, last_committed
        if on == number_mode:
            return
        if on:
            builder.flush()
        number_mode = on
        recent.clear()
        stable_label, stable_count, last_committed = None, 0, None
        if announce:
            say("Chế độ SỐ" if on else "Chế độ CHỮ")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)                 # lật gương: giống lúc thu dữ liệu
        now = time.monotonic()
        t0 = time.perf_counter()
        fl = extractor.process(frame, need_pose=gest is not None)
        motion, state = tracker.update(fl)

        # ---- ngừng ký một lúc -> kết thúc từ đang đánh vần ----
        if state == "none":
            none_since = none_since or now
            if builder.spelling and now - none_since >= cs.WORD_GAP_SECONDS:
                builder.flush()
                say("Kết thúc từ đánh vần")
                set_mode(False, announce=False)      # hết câu/từ: về chế độ CHỮ
        else:
            none_since = None

        # ---- CHỮ CÁI: chỉ đọc khi tay đứng yên ----
        letter_text = None
        if state == "still" and alpha is not None and now >= letters_blocked_until:
            hand = main_hand(fl.hand_list)
            if hand is not None:
                label, conf = alpha.predict(hand, allowed=alpha.allowed_for(number_mode))
                good = conf >= config.ALPHABET_CONF and label != config.IDLE_LABEL
                recent.append(label if good else None)
                voted = collections.Counter(recent).most_common(1)[0][0]
                letter_text = f"{voted} ({conf:.2f})" if voted else None
                if voted is not None and voted == stable_label:
                    stable_count += 1
                else:
                    stable_label, stable_count = voted, 1
                if voted is not None and stable_count >= config.ALPHABET_HOLD_FRAMES and voted != last_committed:
                    log_event("dau" if is_mark(voted) else ("chu_so" if voted.isdigit() else "chu_cai"), voted)
                    if is_mark(voted):
                        say(MARK_NAMES[voted] + (" → " + builder.spelling_text() if builder.add_mark(voted)
                                                 else ": chưa có chữ để gắn dấu"))
                    else:
                        builder.add_letter(voted)
                        say(f"{'Số' if voted.isdigit() else 'Chữ'}: {voted}")
                    last_committed = voted
        else:
            recent.clear()
            stable_label, stable_count = None, 0
            if state in ("moving", "none"):
                last_committed = None              # cho phép ký lại cùng một chữ (vd. "OO") sau khi cử động tay

        # ---- CỬ CHỈ / DẤU: chỉ đọc khi cửa sổ gần nhất có chuyển động ----
        if gest is not None:
            buf.append((now, fl, motion))
            while buf and now - buf[0][0] > config.SEQ_SECONDS:
                buf.popleft()
            frame_i += 1
            if need_still and state in ("still", "none"):
                need_still = False                 # sau khi nhận 1 cử chỉ, chờ tay yên rồi mới nhận cử chỉ tiếp
            span = buf[-1][0] - buf[0][0] if len(buf) > 1 else 0.0
            if (now >= cooldown_until and not need_still and frame_i % config.GESTURE_PREDICT_EVERY == 0
                    and len(buf) >= 8 and span >= 0.85 * config.SEQ_SECONDS):
                moved = max(m for _, _, m in buf) > tracker.hi
                hand_frac = float(np.mean([f.hand_present.any() for _, f, _ in buf]))
                if moved and hand_frac >= 0.3:
                    label, conf = gest.predict([(t, f) for t, f, _ in buf])
                    cur, cur_until = (label, conf), time.time() + 1.0
                    good = label != config.IDLE_LABEL and conf >= config.GESTURE_CONF
                    preds.append(label if good else None)
                    if len(preds) == preds.maxlen and preds[0] is not None and len(set(preds)) == 1:
                        if label in (MODE_NUMBER_TOKEN, MODE_LETTER_TOKEN):
                            log_event("che_do", label)
                            set_mode(label == MODE_NUMBER_TOKEN)
                        elif is_mark(label):
                            log_event("dau", label)
                            if builder.add_mark(label):
                                say(f"{MARK_NAMES[label]} → {builder.spelling_text()}")
                            else:
                                say(f"{MARK_NAMES[label]}: chưa có chữ để gắn dấu")
                        else:
                            log_event("tu", label)
                            builder.add_word(label)
                            set_mode(False, announce=False)      # sau một từ cử chỉ: về chế độ CHỮ
                            say(f"Từ: {label}")
                        cooldown_until = now + config.GESTURE_COOLDOWN
                        need_still = True
                        letters_blocked_until = now + cs.LETTER_BLOCK_AFTER_GESTURE   # tránh đọc nhầm chữ cái ngay sau nét dấu
                        buf.clear(); preds.clear(); recent.clear()
                        stable_label, stable_count, last_committed = None, 0, None
                else:
                    preds.clear()
        gesture_text = f"{cur[0]} ({cur[1]:.2f})" if cur and time.time() < cur_until else None
        lat.append((time.perf_counter() - t0) * 1000)
        if test:
            test.tick(now, bool(fl.hand_present.any()), lat[-1])

        # ---- giao diện ----
        draw_landmarks(frame, fl, draw_pose=gest is not None)
        t_now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        sentence = builder.text()
        if len(sentence) > 55:
            sentence = "…" + sentence[-54:]
        items = [
            (f"Tay: {STATE_TEXT[state]}   chuyển động {motion:.3f} (ngưỡng {tracker.lo:.3f}/{tracker.hi:.3f})   "
             f"FPS {fps:4.1f}", (15, 8), 20, (255, 255, 255)),
            (f"[{'SỐ' if number_mode else 'CHỮ'}] {'Số' if number_mode else 'Chữ cái'}: {letter_text or '-'}      "
             f"Cử chỉ/dấu: {gesture_text or '-'}", (15, 36), 26, (0, 255, 0)),
            (f"Đang đánh vần: {builder.spelling_text() or '-'}", (15, 72), 28, (0, 220, 255)),
            ("Câu: " + sentence, (15, 110), 34, (255, 255, 255)),
            (note if time.time() < note_until else "", (15, 156), 22, (0, 165, 255)),
            ("SPACE: hết từ | n: chế độ số/chữ | b: hoàn tác | c: xoá hết | ,/. : độ nhạy | q: thoát",
             (15, frame.shape[0] - 32), 20, (255, 255, 255)),
        ]
        if test:
            items.append((test.status(), (15, 190), 26, (0, 0, 255)))
        draw_texts(frame, items, panel=(0, 0, frame.shape[1], 230 if test else 190))
        cv2.imshow("VSL - Ghep cau", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or (test and test.finished):
            break
        elif key == ord(" "):
            if builder.flush():
                say("Kết thúc từ đánh vần")
        elif key == ord("n"):
            set_mode(not number_mode)
        elif key == ord("b"):
            builder.undo()
        elif key == ord("c"):
            builder.clear()
        elif key in (ord(","), ord(".")):
            f = 0.85 if key == ord(",") else 1.18
            tracker.hi, tracker.lo = tracker.hi * f, tracker.lo * f
            say(f"Ngưỡng chuyển động: {tracker.lo:.3f} / {tracker.hi:.3f}")

    extractor.close()
    cap.release()
    cv2.destroyAllWindows()
    if test and test.started:
        test.save()
    stats = summarize_latency({"sentence": lat})
    for m, s in stats.items():
        print(f"\nĐộ trễ: trung bình {s['mean_ms']:.1f} ms | median {s['median_ms']:.1f} | p95 {s['p95_ms']:.1f} "
              f"| ~{s['fps_pipeline']:.0f} FPS ({s['frames']} frame)")
    if stats:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.RESULTS_DIR / "latency_sentence.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    print(f"Câu cuối cùng: {builder.text()}")
    print(f"(Ngưỡng chuyển động đã chỉnh: MOVE_LO={tracker.lo:.3f}, MOVE_HI={tracker.hi:.3f} -> ghi vào config_sentence.py nếu ổn)")


if __name__ == "__main__":
    main()
