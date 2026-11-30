# Nhận diện Ngôn ngữ Ký hiệu Việt Nam (VSL)

Ứng dụng nhận diện bàn tay bằng MediaPipe, dự đoán chữ cái tĩnh và cử chỉ/dấu động, sau đó ghép thành câu tiếng Việt bằng [SentenceBuilder](vsl/vietnamese.py).

## Chức năng chính

- Nhận diện chữ cái và chữ số tĩnh bằng MediaPipe Hands.
- Nhận diện cử chỉ, từ và dấu thanh bằng MediaPipe Hands + Pose.
- Hiển thị hai bàn tay, hai vai, khuỷu tay, cổ tay và trạng thái đang ký.
- Ghép chữ cái thành từ, gắn dấu tiếng Việt bằng Unicode NFC.
- Ghép từ/cử chỉ thành câu.
- Kiểm tra tỉ lệ nhận nhầm khi người dùng không ký.
- Huấn luyện, kiểm tra dữ liệu, ablation và đường cong học.

Lưu ý: thư mục `data/` không kèm dữ liệu VSL thực tế. Các nhãn trong `config/labels_alphabet.txt` và `config/labels_gesture.txt` là danh sách khởi đầu; trước khi thu dữ liệu, cần thống nhất chính xác cách ký với người am hiểu VSL.

## Yêu cầu môi trường

- Windows, webcam.
- Python 3.10–3.12.
- Khuyên dùng môi trường ảo.
- PyTorch cần có khi huấn luyện hoặc chạy nhận diện cử chỉ.

## Cài đặt lần đầu

Mở PowerShell tại thư mục gốc dự án:

```powershell
cd D:\PYTHON\Final-Computer-Vision

python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường, có thể cài và chạy trực tiếp bằng Python trong `venv`:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe selftest.py
```

MediaPipe thường tự tải hai model lần đầu chạy:

- `models/mediapipe/hand_landmarker.task`
- `models/mediapipe/pose_landmarker_lite.task`

Nếu máy không tải được tự động, đặt hai tệp `.task` vào thư mục `models/mediapipe/`.

## Cấu trúc file chính

```text
Final-Computer-Vision/
├── collect_alphabet.py          # Chuyển tiếp sang scripts/collect_alphabet.py
├── collect_gesture.py           # Chuyển tiếp sang scripts/collect_gesture.py
├── train_alphabet.py            # Chuyển tiếp sang scripts/train_alphabet.py
├── train_gesture.py             # Chuyển tiếp sang scripts/train_gesture.py
├── sentence_app.py              # Chuyển tiếp sang scripts/sentence_app.py
├── selftest.py                  # Chuyển tiếp sang scripts/selftest.py
│
├── config/
│   ├── labels_alphabet.txt      # Nhãn chữ cái, dấu hình, số và idle
│   └── labels_gesture.txt       # Nhãn cử chỉ/từ và idle
│
├── data/
│   ├── alphabet.csv             # Dữ liệu chữ cái: person, label, tọa độ tay
│   └── gesture/<nhãn>/          # Mẫu cử chỉ dạng .npz
│
├── models/
│   ├── alphabet_model.joblib    # Model chữ cái
│   ├── gesture_model.pt         # Model cử chỉ
│   └── mediapipe/               # Model MediaPipe Hands/Pose
│
├── results/                     # Model metrics, biểu đồ, log và dữ liệu kiểm tra
│
├── scripts/
│   ├── collect_alphabet.py      # Thu dữ liệu chữ cái
│   ├── collect_gesture.py       # Thu dữ liệu cử chỉ/dấu
│   ├── train_alphabet.py        # Huấn luyện chữ cái
│   ├── train_gesture.py         # Huấn luyện cử chỉ
│   ├── sentence_app.py          # App ghép câu
│   ├── check_data.py            # Kiểm tra đủ dữ liệu chưa
│   ├── learning_curve.py        # Đánh giá đường cong học
│   ├── ablation.py              # So sánh đặc trưng/kiến trúc
│   └── selftest.py              # Tự kiểm tra 5 phần
│
└── vsl/
    ├── config.py                # Đường dẫn, camera, kích thước, ngưỡng chung
    ├── config_sentence.py       # Ngưỡng nhận cử chỉ và thời gian giữ chữ
    ├── landmark_extractor.py    # Trích xuất và vẽ tay/pose
    ├── features.py              # Vector đặc trưng tay và chuỗi
    ├── predictors.py            # AlphabetPredictor và GesturePredictor
    ├── gesture_model.py         # Kiến trúc LSTM/GRU
    ├── vietnamese.py            # Ghép chữ, dấu và từ thành câu
    ├── ui.py                    # Vẽ chữ lên OpenCV
    ├── reporting.py             # Hàm ghi metrics/CSV
    └── nosign.py                # Test nhận nhầm khi không ký
```

Các lệnh khởi chạy ở thư mục gốc đều chuyển tới file tương ứng trong `scripts/`. Có thể dùng cả `python sentence_app.py` lẫn `python -m scripts.sentence_app`.

## Quy trình chạy lần lượt

### 1. Kiểm tra hệ thống

```powershell
python selftest.py
```

Để thử camera trong phần MediaPipe:

```powershell
python selftest.py --camera
```

Tự kiểm tra chạy các module bằng dữ liệu giả trong thư mục tạm, không ghi đè dữ liệu thật.

### 2. Thống nhất nhãn

Sửa hai file:

- `config/labels_alphabet.txt`: chữ cái, chữ số, nhãn `idle`, nhãn dấu hình.
- `config/labels_gesture.txt`: cử chỉ/từ và nhãn `idle`.

Sau khi đổi danh sách nhãn, xóa hoặc tái thu dữ liệu tương ứng. Không nên thay tên nhãn giữa các lần thu.

### 3. Thu dữ liệu chữ cái

```powershell
python collect_alphabet.py --person A
```

Thay `A` bằng mã người khác, ví dụ `B`, `C`, `D`.

Phím:

- `r`: bắt đầu/dừng ghi.
- `n` / `p`: nhãn kế/trước.
- `d` hoặc `u`: xoá batch mới nhất vừa ghi trong phiên.
- `q`: thoát.

Mỗi nhãn nên thu khoảng 250 khung hình cho từng người. Giữ hình tay đúng nhãn nhưng thay đổi nhẹ khoảng cách, vị trí, góc cổ tay và góc camera.

Chữ số phải thu trong cùng quy trình. Khi chạy app, chế độ `SỐ` dùng các nhãn chữ số và chế độ `CHỮ` dùng các nhãn còn lại để giảm nhầm hình giữa chữ `V` với số `2`, chữ `O` với số `0`.

### 4. Thu dữ liệu cử chỉ và dấu

```powershell
python collect_gesture.py --person A
```

- Ngồi cách webcam vừa đủ để thấy hai vai và hai bàn tay.
- Thực hiện cử chỉ hoàn chỉnh trong khoảng 1,5 giây.
- Hướng tới 40–60 mẫu mỗi cử chỉ/dấu, cộng dữ liệu của ít nhất 3–5 người.
- Phải thu đủ nhãn `idle`: tay nghỉ, tay thay đổi tự nhiên, thao tác tay không thuộc bộ ký hiệu.

Phím:

- `SPACE`: chuẩn bị 2 giây rồi ghi 1 mẫu khoảng 1,5 giây.
- `n` / `p`: nhãn kế/trước.
- `d`: xoá mẫu mới nhất vừa ghi trong phiên.
- `q`: thoát.

Ứng dụng thu giữ tối đa `SEQ_LEN = 30` frame sau khi lấy mẫu lại theo thời gian. Dữ liệu được lưu vào `data/gesture/<nhãn>/<person>_<timestamp>.npz`.

### 5. Kiểm tra dữ liệu

```powershell
python -m scripts.check_data
```

Bảng kiểm tra được lưu:

- `results/data_check_alphabet.csv`
- `results/data_check_gesture.csv`

Mục tiêu tối thiểu:

- Mỗi nhãn chữ cái có khoảng 250 frame/người.
- Cử chỉ có khoảng 40–60 mẫu/nhãn.
- Ít nhất 3 người; khuyên 5–6 người để đánh giá khác signer.
- Mẫu cử chỉ thấy tay ít nhất 50% frame.
- Mẫu cử chỉ thấy vai/thân ít nhất 70% frame.

### 6. Huấn luyện model chữ cái

```powershell
python train_alphabet.py
```

Tùy chọn:

```powershell
python train_alphabet.py --compare
python train_alphabet.py --no-mirror
```

- `--compare`: so sánh dữ liệu có/không lật gương.
- `--no-mirror`: không dùng bản lật gương.

Model được lưu tại `models/alphabet_model.joblib`. Kết quả gồm `results/alphabet_metrics.json`, `results/alphabet_confusion.png` và các metric theo người.

### 7. Huấn luyện model cử chỉ

```powershell
python train_gesture.py
```

Chạy thử nhanh:

```powershell
python train_gesture.py --quick
```

Các tùy chọn quan trọng:

```powershell
python train_gesture.py --epochs 15 --hidden 64 --layers 2 --aug 3
python train_gesture.py --archs lstm gru --final gru
python train_gesture.py --no-final
python train_gesture.py --tag seed1 --seed 1
```

- `--quick`: chạy ít epoch và ít augmentation.
- `--archs`: kiến trúc huấn luyện, mặc định cả `lstm` và `gru`.
- `--final`: ép kiến trúc được lưu cho app.
- `--no-final`: bỏ bước train lại toàn bộ dữ liệu để lưu model.
- `--tag`: lưu kết quả trong thư mục con của `results/`.

Model được lưu tại `models/gesture_model.pt`.

### 8. Chạy ablation

```powershell
python -m scripts.ablation alphabet
python -m scripts.ablation gesture
python -m scripts.ablation all --quick
```

Tùy chọn:

```powershell
python -m scripts.ablation alphabet --models RandomForest MLP --stride 3
python -m scripts.ablation gesture --arch gru --epochs 40 --aug 3
```

Kết quả được lưu dưới `results/ablation_*.csv`, `.json` và `.png`.

### 9. Vẽ đường cong học

```powershell
python -m scripts.learning_curve alphabet
python -m scripts.learning_curve gesture
```

Chạy nhanh:

```powershell
python -m scripts.learning_curve alphabet --quick
python -m scripts.learning_curve gesture --quick
```

Tùy chọn cử chỉ:

```powershell
python -m scripts.learning_curve gesture --ks 1 3 5 --repeats 2
```

Nếu đường cong gần phẳng ở cuối, thêm dữ liệu ít cải thiện. Nếu còn dốc, cần thu thêm người hoặc mẫu.

### 10. Chạy app ghép câu

```powershell
python sentence_app.py
```

Ứng dụng sẽ dùng model nào tồn tại:

- Chỉ có model chữ cái: nhận chữ/từ đánh vần tĩnh.
- Chỉ có model cử chỉ: nhận cử chỉ/từ/dấu.
- Có cả hai: ghép đầy đủ câu.

Trong app:

- Tay đứng yên: nhận chữ cái/chữ số.
- Tay di chuyển: gom thành đoạn cử chỉ/dấu.
- Cần thấy đủ hai vai để Pose được dùng cho cử chỉ.
- Giao diện hiển thị `Tay: 0/2`, trạng thái vai và kết quả dự đoán.

Phím:

- `SPACE`: kết thúc từ đang đánh vần ngay.
- `n`: đổi giữa chế độ `CHỮ` và `SỐ`.
- `b`: hoàn tác bước cuối.
- `c`: xóa toàn bộ câu.
- `,` / `.`: tăng/giảm độ nhạy phát hiện chuyển động.
- `q`: thoát ứng dụng.

**Cách kết thúc trong app hiện tại**

- Một từ đánh vần kết thúc tự động nếu không thấy tay trong `1.5 giây`.
- Có thể nhấn `SPACE` để kết thúc từ sớm.
- Cử chỉ/từ sẽ được thêm vào câu tự động sau khi mô hình xác nhận.
- Khi bấm `q`, phiên kết thúc và app in câu cuối cùng.
- Bấm `c` chỉ xóa câu hiện tại.
- Hiện chưa có một cử chỉ/chấm câu tự động kết thúc cả câu. Nếu cần, hãy thêm nhãn như `KET_THUC`/`CHAM` vào `labels_gesture.txt` và xử lý trong `commit_gesture()` của `scripts/sentence_app.py`.

### 11. Kiểm tra nhận nhầm khi không ký

Chạy test không ký trong 120 giây:

```powershell
python sentence_app.py --nosign 120 --scenario tay_nghi --person A
```

Các kịch bản:

- `tay_nghi`
- `khong_co_tay`
- `tay_tu_do`
- `noi_chuyen`
- `hinh_tay_la`

Kết quả được lưu trong `results/nosign_log.csv`.

Xem bảng tổng hợp:

```powershell
python sentence_app.py --summary
```

Bảng tổng hợp dài hạn được lưu tại `results/nosign_summary.csv`.

## Cấu hình thường dùng

Các ngưỡng nhận diện cử chỉ nằm trong [vsl/config.py](vsl/config.py) và [vsl/config_sentence.py](vsl/config_sentence.py).

- `SEQ_SECONDS`: độ dài cửa sổ cử chỉ, mặc định 1.5 giây.
- `SEQ_LEN`: số frame sau resampling, mặc định 30.
- `GESTURE_CONF`: độ tin cậy tối thiểu của cử chỉ.
- `GESTURE_CONFIRM`: số lần dự đoán trùng nhau để xác nhận.
- `ALPHABET_CONF`: độ tin cậy tối thiểu của chữ cái.
- `ALPHABET_HOLD_FRAMES`: số frame giữ tay yên trước khi nhận chữ.
- `MOVE_HI` / `MOVE_LO`: ngưỡng phát hiện tay di chuyển/đứng yên.
- `STILL_FRAMES`: số frame cần giữ yên để đọc chữ cái.
- `WORD_GAP_SECONDS`: thời gian không thấy tay để tự kết thúc từ.
- `POSE_EVERY_IDLE`: chu kỳ chạy Pose khi tay đứng yên.
- `POSE_HOLD_SECONDS`: thời gian giữ pose gần nhất.

## Khi model dự đoán sai

1. Chạy `python -m scripts.check_data` để kiểm tra dữ liệu.
2. Kiểm tra nhãn, số lượng mẫu và người thu.
3. Thêm nhãn `idle` trong cả hai bộ dữ liệu.
4. Thu lại dữ liệu cử chỉ ở khoảng cách đủ thấy hai vai.
5. Huấn luyện lại chữ cái/cử chỉ.
6. Chạy test `--nosign` với các kịch bản không ký.
7. Chỉ báo cáo accuracy thật khi kết quả được tính trên người chưa xuất hiện trong tập train/validation.
