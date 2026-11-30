"""APP GHÉP CÂU (bản mượt): một app duy nhất, không cần chuyển chế độ.

Bạn ký liên tục:  tôi  tên  là  H  O  [dấu mũ]  [dấu huyền]  N  G   ->   "tôi tên là HỒNG"

CÁCH APP PHÂN BIỆT CHỮ CÁI VÀ CỬ CHỈ (không bị lẫn nhau):
- Tay ĐỨNG YÊN và được giữ ổn định  -> CHỮ CÁI (model chữ cái, chạy từng frame như trước, rất nhanh).
- Tay DI CHUYỂN liên tục đủ lâu     -> một "ĐOẠN CHUYỂN ĐỘNG" (một lần ký cử chỉ/dấu).
        Chỉ khi đoạn chuyển động KẾT THÚC (tay dừng lại hoặc ra khỏi khung hình), app mới phân loại cả đoạn đó
        một lần bằng model cử chỉ (tay + pose). Nhờ vậy:
- nhích tay chỉnh hình chữ cái (chuyển động ngắn)     -> KHÔNG bị hiểu thành cử chỉ
- đang giữ yên một chữ cái                              -> KHÔNG chạy model cử chỉ
- đang ký cử chỉ (kể cả dừng ngắn giữa chừng)           -> KHÔNG đọc chữ cái
        Đoạn chuyển động bị loại (nhãn idle hoặc độ tin cậy thấp) thì tay đứng yên sau đó vẫn đọc được chữ cái.
- Pose (vai/khuỷu/cổ tay) được chạy CHẬM khi tay đứng yên (cứ vài frame một lần, giữ lại kết quả gần nhất)
    và chạy MỌI frame khi tay đang di chuyển/phân loại cử chỉ, nên đọc chữ cái vẫn nhanh như khi không có pose,
    còn cử chỉ vẫn có đủ hand + pose như lúc huấn luyện và giao diện luôn hiển thị cả tay lẫn vai.
- Nhãn bắt đầu bằng DAU_ ghép vào từ đang đánh vần; MODE_SO/MODE_CHU đổi chế độ số/chữ; nhãn khác là một từ.
- Không thấy tay ~1,5 giây -> kết thúc từ đang đánh vần.

KIỂM TRA KHÔNG KÝ HIỆU:
  python sentence_app.py --nosign 120 --scenario tay_nghi --person A    # test 120 giây, KHÔNG ký hiệu gì
  python sentence_app.py --summary                                     # bảng tổng hợp mọi lần test

Phím:  SPACE = kết thúc từ | n = đổi chế độ SỐ/CHỮ | b = hoàn tác | c = xoá hết | q = thoát
       ,  = nhạy hơn với chuyển động | . = đỡ nhạy hơn
Các hằng số chỉnh được (tuỳ chọn, thêm vào vsl/config_sentence.py; không có thì dùng mặc định bên dưới):
  SEGMENT_MIN_MOVING_FRAMES, SEGMENT_END_STILL_FRAMES, SEGMENT_MAX_SECONDS, POSE_EVERY_IDLE, POSE_HOLD_SECONDS,
  GESTURE_EVAL_GAP_FRAMES, GESTURE_CONFIRM_EVALS
"""
import argparse
import collections
import json
import time

import cv2
import numpy as np

from vsl import config
from vsl import config_sentence as cs
from vsl.features import hand_scale, main_hand
from vsl.landmark_extractor import LandmarkExtractor, draw_landmarks, open_camera
from vsl.nosign import SCENARIOS, NoSignTest, print_summary
from vsl.predictors import AlphabetPredictor
from vsl.ui import draw_texts
from vsl.vietnamese import MARK_NAMES, SentenceBuilder, is_mark

# ---- hằng số chỉnh được (đọc từ config_sentence.py nếu có) ----
MIN_MOVING = getattr(cs, "SEGMENT_MIN_MOVING_FRAMES", 7)      # cần ít nhất ngần này frame "đang di chuyển" mới là 1 cử chỉ
END_STILL = getattr(cs, "SEGMENT_END_STILL_FRAMES", 4)        # tay dừng thêm ngần này frame thì đoạn chuyển động kết thúc
MAX_SEGMENT_S = getattr(cs, "SEGMENT_MAX_SECONDS", 1.6)       # chuyển động liên tục lâu hơn: phân loại luôn cửa sổ gần nhất
POSE_EVERY_IDLE = getattr(cs, "POSE_EVERY_IDLE", 1)           # tay đứng yên: chạy pose mỗi ngần này frame để giữ vai ổn định
POSE_HOLD_S = getattr(cs, "POSE_HOLD_SECONDS", 2.0)           # giữ pose gần nhất tối đa ngần này giây khi chưa chạy pose mới
EVAL_GAP = getattr(cs, "GESTURE_EVAL_GAP_FRAMES", 3)          # khoảng cách giữa các lần phân loại xác nhận
CONFIRM_EVALS = getattr(cs, "GESTURE_CONFIRM_EVALS", min(2, config.GESTURE_CONFIRM))


def summarize_latency(lat):
    out = {}
    for mode, v in lat.items():
        if len(v) > 10:
            a = np.array(v)
            out[mode] = {
                "frames": int(len(a)),
                "mean_ms": float(a.mean()),
                "median_ms": float(np.median(a)),
                "p95_ms": float(np.percentile(a, 95)),
                "fps_pipeline": float(1000 / a.mean()),
            }
    return out


# Chế độ SỐ / CHỮ: cứ ký "MODE_SO" (cử chỉ) hoặc bấm phím n để vào chế độ SỐ, "MODE_CHU" hoặc n lần nữa để về CHỮ.
MODE_NUMBER_TOKEN, MODE_LETTER_TOKEN = "MODE_SO", "MODE_CHU"

STATE_TEXT = {
    "none": "không thấy tay",
    "settling": "chờ tay ổn định",
    "still": "đứng yên (đọc CHỮ CÁI)",
    "moving": "đang di chuyển (cử chỉ/dấu)",
}


class MotionTracker:
    """Đo mức chuyển động của bàn tay: độ dịch trung bình của 21 điểm giữa 2 frame, chia cho kích thước bàn tay."""

    def __init__(self, hi, lo, still_frames):
        self.hi, self.lo, self.still_frames = hi, lo, still_frames
        self.reset()

    def reset(self):
        self.prev = self.prev_present = None
        self.ema, self.state, self.still_count, self.raw = 0.0, "none", 0, 0.0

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
        self.raw = v                                # chuyển động thô của frame này (chưa làm mượt)
        self.ema = 0.6 * self.ema + 0.4 * v
        if self.ema > self.hi:
            self.state, self.still_count = "moving", 0
        elif self.ema < self.lo:
            self.still_count += 1
            if self.still_count >= self.still_frames:
                self.state = "still"
            elif self.state == "none":
                self.state = "settling"
        else:                                       # vùng trễ giữa lo và hi: giữ trạng thái cũ
            if self.state == "none":
                self.state = "settling"
            if self.state != "still":
                self.still_count = 0
        return self.ema, self.state


class SegmentTracker:
    """Gom các frame "đang di chuyển" thành MỘT ĐOẠN CHUYỂN ĐỘNG (= một lần ký cử chỉ/dấu).

    update() trả về:
      "end_valid"  đoạn kết thúc và đủ dài (>= min_moving frame di chuyển) -> cần phân loại cử chỉ
      "end_short"  đoạn kết thúc nhưng quá ngắn (nhích tay chỉnh hình chữ cái) -> bỏ qua
      "long"       đang di chuyển liên tục quá lâu -> phân loại cửa sổ gần nhất nhưng đoạn vẫn tiếp tục
      None         chưa có gì
    """

    def __init__(self, min_moving, end_still, max_seconds):
        self.min_moving, self.end_still, self.max_seconds = min_moving, end_still, max_seconds
        self.reset()

    def reset(self):
        self.active, self.moving_frames, self.still_run, self.start = False, 0, 0, None

    def update(self, state, now, active_frame=True):
        """active_frame: frame này có chuyển động thật (chuyển động thô > ngưỡng thấp). Chỉ những frame như vậy
        mới được tính vào độ dài đoạn, để một cú nhích tay ngắn (đuôi làm mượt kéo dài trạng thái "moving")
        không bị tính là cử chỉ."""
        if state == "moving":
            if not self.active:
                self.active, self.start, self.moving_frames, self.still_run = True, now, 0, 0
            self.still_run = 0
        elif self.active:
            self.still_run += 1
        if self.active and active_frame:
            self.moving_frames += 1
        if not self.active:
            return None
        if state == "none" or self.still_run >= self.end_still:
            ev = "end_valid" if self.moving_frames >= self.min_moving else "end_short"
            self.reset()
            return ev
        if state == "moving" and now - self.start >= self.max_seconds and self.moving_frames >= self.min_moving:
            self.start = now
            return "long"
        return None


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
        print(
            f"TEST KHÔNG KÝ HIỆU: {SCENARIOS[args.scenario]}. Có 5 giây chuẩn bị, sau đó {args.nosign} giây đo. "
            f"KHÔNG ký hiệu gì cả."
        )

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

    use_pose = gest is not None
    extractor = LandmarkExtractor(use_pose=use_pose)
    cap = open_camera()
    tracker = MotionTracker(cs.MOVE_HI, cs.MOVE_LO, cs.STILL_FRAMES)
    seg = SegmentTracker(MIN_MOVING, END_STILL, MAX_SEGMENT_S)
    builder = SentenceBuilder()

    recent = collections.deque(maxlen=config.ALPHABET_VOTE_WINDOW)
    stable_label, stable_count, last_committed = None, 0, None
    buf = collections.deque()                              # cửa sổ chuỗi landmark gần nhất: (thời gian, FrameLandmarks)
    decision = None                                        # đang phân loại một đoạn chuyển động
    frame_i, cooldown_until, none_since, letters_blocked_until = 0, 0.0, None, 0.0
    pose_cache, prev_state = None, "none"                  # pose gần nhất đã đo: (mảng pose, thời gian)
    number_mode = False                                    # False = đọc CHỮ CÁI, True = đọc CHỮ SỐ
    lat, fps, t_prev = [], 0.0, time.perf_counter()
    note, note_until, cur, cur_until = "", 0.0, None, 0.0
    pose_runs = 0
    post_block = getattr(cs, "POST_GESTURE_BLOCK_SECONDS", getattr(cs, "LETTER_BLOCK_AFTER_GESTURE", 0.35))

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

    def commit_gesture(label, now):
        """Nhận một cử chỉ/dấu đã được phân loại xong."""
        nonlocal cooldown_until, letters_blocked_until, stable_label, stable_count, last_committed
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
            set_mode(False, announce=False)               # sau một từ cử chỉ: về chế độ CHỮ
            say(f"Từ: {label}")
        cooldown_until = now + config.GESTURE_COOLDOWN
        letters_blocked_until = now + post_block         # tránh đọc nhầm chữ cái ngay sau nét dấu
        recent.clear()
        stable_label, stable_count, last_committed = None, 0, None

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)                       # lật gương: giống lúc thu dữ liệu
        now = time.monotonic()
        t0 = time.perf_counter()
        frame_i += 1

        # ---- landmark: tay mọi frame; pose chạy mọi frame khi cử động/phân loại, chạy định kỳ khi đứng yên ----
        need_pose_now = use_pose and (
            seg.active
            or decision is not None
            or prev_state == "moving"
            or pose_cache is None
            or frame_i % POSE_EVERY_IDLE == 0
        )
        fl = extractor.process(frame, need_pose=need_pose_now)
        if need_pose_now:
            pose_runs += 1

        if use_pose:
            if need_pose_now and fl.pose_present and fl.pose is not None:
                pose_cache = (fl.pose.copy(), now)
            elif need_pose_now:
                pose_cache = None
                fl.pose_present = False
            elif pose_cache is not None and (now - pose_cache[1]) <= POSE_HOLD_S:
                fl.pose = pose_cache[0].copy()
                fl.pose_present = True
            else:
                fl.pose_present = False

        motion, state = tracker.update(fl)
        prev_state = state
        event = seg.update(state, now, tracker.raw > tracker.lo)

        # ---- ngừng ký một lúc -> kết thúc từ đang đánh vần ----
        if state == "none":
            none_since = none_since or now
            if builder.spelling and now - none_since >= cs.WORD_GAP_SECONDS:
                builder.flush()
                say("Kết thúc từ đánh vần")
                set_mode(False, announce=False)          # hết từ đánh vần: về chế độ CHỮ
        else:
            none_since = None

        # ---- CỬ CHỈ / DẤU (dùng cả tay + pose): chỉ phân loại khi một ĐOẠN CHUYỂN ĐỘNG kết thúc ----
        if gest is not None:
            buf.append((now, fl))
            while buf and now - buf[0][0] > config.SEQ_SECONDS:
                buf.popleft()
            span = buf[-1][0] - buf[0][0] if len(buf) > 1 else 0.0
            if event in ("end_valid", "long") and decision is None and now >= cooldown_until:
                pose_frac = float(np.mean([f.pose_present for _, f in buf]))
                hand_frac = float(np.mean([f.hand_present.any() for _, f in buf]))
                if len(buf) < 8 or span < 0.85 * config.SEQ_SECONDS:
                    pass                                 # mới khởi động, chưa đủ cửa sổ
                elif pose_frac < 0.5:
                    say("Không thấy vai/thân: ngồi lùi ra để camera thấy cả hai vai (cử chỉ cần pose)", 4.0)
                elif hand_frac >= 0.3:
                    decision = {"preds": [], "next": frame_i}
            if decision is not None and frame_i >= decision["next"]:
                label, conf = gest.predict(list(buf))
                decision["preds"].append((label, conf))
                decision["next"] = frame_i + EVAL_GAP
                cur, cur_until = (label, conf), time.time() + 1.5
                if len(decision["preds"]) >= CONFIRM_EVALS:
                    preds = decision["preds"]
                    agree = len({p[0] for p in preds}) == 1
                    sure = all(p[1] >= config.GESTURE_CONF for p in preds)
                    final = preds[-1][0]
                    decision = None
                    if agree and sure and final != config.IDLE_LABEL:
                        commit_gesture(final, now)
                        buf.clear()
                    # nếu idle hoặc chưa chắc: không xoá buf để tay đứng yên vẫn đọc được chữ cái
        gesture_text = f"{cur[0]} ({cur[1]:.2f})" if cur and time.time() < cur_until else None

        # ---- CHỮ CÁI: bỏ phiếu nhanh khi tay đứng yên; chỉ nhận chữ khi KHÔNG có cử chỉ đang xử lý ----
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
                letters_ok = not seg.active and decision is None
                if (
                    letters_ok
                    and voted is not None
                    and stable_count >= config.ALPHABET_HOLD_FRAMES
                    and voted != last_committed
                ):
                    log_event("dau" if is_mark(voted) else ("chu_so" if voted.isdigit() else "chu_cai"), voted)
                    if is_mark(voted):
                        say(
                            MARK_NAMES[voted]
                            + (
                                " → " + builder.spelling_text()
                                if builder.add_mark(voted)
                                else ": chưa có chữ để gắn dấu"
                            )
                        )
                    else:
                        builder.add_letter(voted)
                        say(f"{'Số' if voted.isdigit() else 'Chữ'}: {voted}")
                    last_committed = voted
        else:
            recent.clear()
            stable_label, stable_count = None, 0
        if event in ("end_valid", "long") or state == "none":
            last_committed = None                    # đã có chuyển động thật / hạ tay: cho phép ký lại cùng một chữ (vd. "OO")

        lat.append((time.perf_counter() - t0) * 1000)
        if test:
            test.tick(now, bool(fl.hand_present.any()), lat[-1])

        # ---- giao diện: luôn vẽ cả bàn tay và vai/pose khi có model cử chỉ ----
        draw_landmarks(frame, fl, draw_pose=use_pose)
        t_now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        sentence = builder.text()
        if len(sentence) > 55:
            sentence = "…" + sentence[-54:]
        seg_text = ""
        if decision is not None:
            seg_text = "  | đang phân loại cử chỉ..."
        elif seg.active:
            seg_text = f"  | đoạn chuyển động {seg.moving_frames}/{MIN_MOVING}"
        pose_text = "" if not use_pose else f"   Vai/Pose: {'có' if fl.pose_present else 'KHÔNG THẤY'}"
        hand_count = int(fl.hand_present.sum())
        readiness_text = f"Tay: {hand_count}/2   Vai: {'đủ 2 vai' if fl.pose_present else 'thiếu vai'}"
        items = [
            (
                f"Tay: {STATE_TEXT[state]}   chuyển động {motion:.3f} (ngưỡng {tracker.lo:.3f}/{tracker.hi:.3f})   "
                f"FPS {fps:4.1f}{pose_text}{seg_text}",
                (15, 8),
                20,
                (255, 255, 255),
            ),
            (
                f"[{'SỐ' if number_mode else 'CHỮ'}] {'Số' if number_mode else 'Chữ cái'}: {letter_text or '-'}      "
                f"Cử chỉ/dấu: {gesture_text or '-'}",
                (15, 36),
                26,
                (0, 255, 0),
            ),
            (readiness_text, (15, 64), 22, (0, 200, 255)),
            (f"Đang đánh vần: {builder.spelling_text() or '-'}", (15, 94), 28, (0, 220, 255)),
            ("Câu: " + sentence, (15, 132), 34, (255, 255, 255)),
            (note if time.time() < note_until else "", (15, 174), 22, (0, 165, 255)),
            (
                "SPACE: hết từ | n: chế độ số/chữ | b: hoàn tác | c: xoá hết | ,/. : độ nhạy | q: thoát",
                (15, frame.shape[0] - 32),
                20,
                (255, 255, 255),
            ),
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
        print(
            f"\nĐộ trễ: trung bình {s['mean_ms']:.1f} ms | median {s['median_ms']:.1f} | p95 {s['p95_ms']:.1f} "
            f"| ~{s['fps_pipeline']:.0f} FPS ({s['frames']} frame)"
        )
    if use_pose and frame_i:
        print(f"Pose chạy {pose_runs}/{frame_i} frame ({100 * pose_runs / frame_i:.0f}%): tiết kiệm thời gian khi tay đứng yên.")
    if stats:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.RESULTS_DIR / "latency_sentence.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    print(f"Câu cuối cùng: {builder.text()}")
    print(f"(Ngưỡng chuyển động đã chỉnh: MOVE_LO={tracker.lo:.3f}, MOVE_HI={tracker.hi:.3f} -> ghi vào config_sentence.py nếu ổn)")


if __name__ == "__main__":
    main()