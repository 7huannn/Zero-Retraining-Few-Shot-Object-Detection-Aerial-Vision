# Drone Few-shot Detection & Tracking

Pipeline few-shot để phát hiện và theo dõi một đối tượng trong video drone từ một tập ảnh support nhỏ.

<p align="center">
  <img src="result/final_demo/blackbox_0_siamese_intro_v5_15s.gif" alt="Demo pipeline few-shot detection and tracking" width="92%">
</p>

<p align="center">
  <code>YOLOE Visual Prompt</code> · <code>MobileCLIP2 / Siamese Matching</code> · <code>KCF Tracking</code> · <code>JSON + Report + Plot</code>
</p>

## Mục Lục

- [1. Tổng Quan](#1-tổng-quan)
- [2. Demo](#2-demo)
- [3. Kiến Trúc Pipeline](#3-kiến-trúc-pipeline)
- [4. Cấu Trúc Thư Mục](#4-cấu-trúc-thư-mục)
- [5. Cài Đặt Môi Trường](#5-cài-đặt-môi-trường)
- [6. Chuẩn Bị Dữ Liệu & Model Weights](#6-chuẩn-bị-dữ-liệu--model-weights)
- [7. Chạy Nhanh](#7-chạy-nhanh)
- [8. Chạy Thủ Công](#8-chạy-thủ-công)
- [9. Cấu Hình Qua Biến Môi Trường](#9-cấu-hình-qua-biến-môi-trường)
- [10. Đầu Ra](#10-đầu-ra)
- [11. Siamese Training/Evaluation (Tùy Chọn)](#11-siamese-trainingevaluation-tùy-chọn)
- [12. Ghi Chú Vận Hành](#12-ghi-chú-vận-hành)

## 1. Tổng Quan

| Thành phần | Mô tả |
| --- | --- |
| Input | `object_images/*.jpg|*.png` (support) + `drone_video.mp4` |
| Output chính | `result/submission*.json` (bbox theo từng frame/video) |
| Output phụ | `*_report.txt`, `*_stats.png`, debug frames (nếu bật) |
| Runtime | 1 pipeline inference dùng chung, hỗ trợ 2 backend matcher có thể hoán đổi |

Pipeline hiện tại thống nhất trên `inference.py` với hai backend matcher:
- `mobileclip2`
- `siamese`

<p align="center">
  <img src="assets/fewshot_input_output_person1.png" alt="Few-shot input and output example" width="96%">
</p>

## 2. Demo

<p align="center">
  <img src="result/final_demo/blackbox_0_siamese_intro_v5_15s.gif" alt="Demo few-shot detection and tracking" width="92%">
</p>

- GIF demo chính: `result/final_demo/blackbox_0_siamese_intro_v5_15s.gif`
- Một số video demo khác: `result/final_demo/*.mp4`

Nếu GIF không hiển thị trong một số trình xem Markdown cục bộ, mở trực tiếp file:
- `result/final_demo/blackbox_0_siamese_intro_v5_15s.gif`

## 3. Kiến Trúc Pipeline

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline architecture" width="96%">
</p>

```text
preprocessing.py
  -> preprocessed_data/<split>/<SampleID>/initial_vpe.pt
  -> preprocessed_data/<split>/<SampleID>/reference_crops.npy
  -> preprocessed_data/<split>/dataset_metadata.json

inference.py (shared runtime)
  1) YOLOE sinh proposals theo frame
  2) Matcher branch (chọn 1): mobileclip2 hoặc siamese
  3) fuse_scores: detector_score + matcher_score + tracker_bonus
  4) tracker.py / tracker_adapter.py ổn định bbox giữa các lần re-init
  5) xuất JSON + report + plot
```

Cách tính score cho mỗi proposal:
1. `detector_score` từ confidence của YOLOE.
2. `matcher_score` từ backend đã chọn.
3. `tracker_bonus` nếu proposal overlap với bbox tracker trước đó.
4. Chuẩn hóa và weighted fusion theo `w_det`, `w_match`.
5. Gate theo `fused_threshold` và `match_threshold`.

## 4. Cấu Trúc Thư Mục

```text
.
├── assets/                         # Ảnh minh họa cho README
├── configs/demo/                   # Config JSON cho demo/thuyết trình
├── data/                           # Dataset local (ignore khỏi git)
├── docs/                           # Tài liệu và slide
├── models/                         # Model weights local (ignore khỏi git)
├── preprocessed_data/              # Artifact từ preprocessing
├── result/                         # JSON submission, report, plot, demo, debug
├── siamese/                        # Train/evaluate Siamese verifier
├── src/pipeline/                   # Core pipeline modules
├── src/apps/                       # App entrypoints
├── yoloe/                          # Script hỗ trợ YOLO/YOLOE
├── preprocessing.py                # CLI shim -> src/apps/preprocessing.py
├── inference.py                    # CLI shim -> src/apps/inference.py
├── predict.py                      # CLI shim -> src/apps/predict.py
└── predict.sh                      # Runner end-to-end
```

## 5. Cài Đặt Môi Trường

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_env.py
```

Hoặc dùng script:

```bash
./setup_env.sh
```

Dependency chính:

| Package | Vai trò |
| --- | --- |
| `torch`, `torchvision` | Inference và embedding model |
| `ultralytics` | YOLO/YOLOE |
| `opencv-contrib-python` | KCF tracker |
| `scikit-learn` | Color clustering trong preprocessing |
| `matplotlib` | Vẽ thống kê detection rate |

## 6. Chuẩn Bị Dữ Liệu & Model Weights

### 6.1 Public test layout

```text
data/public_test/samples/<SampleID>/
├── drone_video.mp4
└── object_images/
    ├── *.jpg
    └── *.png
```

### 6.2 Train layout

```text
data/train/
├── annotations/annotations.json
└── samples/<SampleID>/
    ├── drone_video.mp4
    └── object_images/
```

### 6.3 Weights tối thiểu

```text
models/
├── yolov8n.pt
├── yoloe-11l-seg.pt
├── yoloe-11s-seg.pt                  # fallback nếu thiếu 11l
└── mobileclip2_image_encoder_fp16.pt
```

Nếu chạy matcher `siamese`, cần thêm checkpoint:

```text
result/siamese/best.pt
```

## 7. Chạy Nhanh

Chạy mặc định (`mobileclip2`):

```bash
./predict.sh
```

Chạy với `siamese` matcher:

```bash
MATCHER=siamese ./predict.sh
```

Chạy so sánh cả hai matcher trên cùng dữ liệu:

```bash
MATCHER=all ./predict.sh
```

Smoke test nhẹ:

```bash
LIMIT_SAMPLES=1 MAX_FRAMES=120 MATCHER=all ./predict.sh
```

## 8. Chạy Thủ Công

### 8.1 Preprocessing

```bash
python preprocessing.py \
  --dataset data/public_test \
  --output-dir preprocessed_data/public_test \
  --yoloe-weights models/yoloe-11l-seg.pt \
  --yolov8-weights models/yolov8n.pt \
  --num-backgrounds 4 \
  --min-aug-scale 0.04 \
  --max-aug-scale 0.20 \
  --vpe-imgsz 640
```

### 8.2 Inference với MobileCLIP2

```bash
python inference.py \
  --preprocessed-dir preprocessed_data/public_test \
  --output-json result/submission_mobileclip2.json \
  --matcher mobileclip2 \
  --clip-encoder-path models/mobileclip2_image_encoder_fp16.pt
```

### 8.3 Inference với Siamese

```bash
python inference.py \
  --preprocessed-dir preprocessed_data/public_test \
  --output-json result/submission_siamese.json \
  --matcher siamese \
  --siamese-checkpoint result/siamese/best.pt
```

### 8.4 Bật debug frames

```bash
python inference.py \
  --preprocessed-dir preprocessed_data/public_test \
  --output-json result/debug_subset.json \
  --limit-videos 1 \
  --max-frames 1200 \
  --save-frames \
  --frames-output-dir result/debug_frames
```

## 9. Cấu Hình Qua Biến Môi Trường

Các biến dưới đây được `predict.sh` hỗ trợ:

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MATCHER` | `mobileclip2` | `mobileclip2`, `siamese`, `all`, `compare` |
| `SIAMESE_CHECKPOINT` | `result/siamese/best.pt` | Checkpoint Siamese |
| `YOLOE_CONF` | `0.001` | Ngưỡng proposal detector |
| `TOP_K` | `24` | Số proposal giữ lại mỗi frame |
| `FUSED_THRESHOLD` | `0.52` | Ngưỡng nhận bbox sau fusion |
| `W_DET` | `0.30` | Trọng số detector score |
| `W_MATCH` | `0.35` | Trọng số matcher score |
| `MATCH_THRESHOLD` | `0.10` | Ngưỡng gate matcher |
| `SIMILARITY_ADD_THRESHOLD` | `0.80` | Ngưỡng thêm support mới |
| `NUM_BACKGROUNDS` | `4` | Số background cho augmentation |
| `MIN_AUG_SCALE` | `0.04` | Tỉ lệ scale object nhỏ nhất khi augment |
| `MAX_AUG_SCALE` | `0.20` | Tỉ lệ scale object lớn nhất khi augment |
| `VPE_IMGSZ` | `640` | Kích thước ảnh cho VPE extractor |
| `LIMIT_SAMPLES` | `0` | Giới hạn số video (0 = tất cả) |
| `MAX_FRAMES` | `0` | Giới hạn số frame/video (0 = tất cả) |

## 10. Đầu Ra

Khi chạy `MATCHER=mobileclip2` hoặc `MATCHER=siamese`:

```text
result/submission.json
result/submission_report.txt
result/submission_stats.png
```

Khi chạy `MATCHER=all` hoặc `MATCHER=compare`:

```text
result/submission_mobileclip2.json
result/submission_mobileclip2_report.txt
result/submission_mobileclip2_stats.png
result/submission_siamese.json
result/submission_siamese_report.txt
result/submission_siamese_stats.png
```

## 11. Siamese Training/Evaluation (Tùy Chọn)

Train lại Siamese verifier:

```bash
python siamese/train.py \
  --config siamese/train_config.yaml \
  --force-rebuild-cache
```

Evaluate checkpoint:

```bash
python siamese/evaluate.py \
  --checkpoint result/siamese/best.pt \
  --config siamese/train_config.yaml \
  --output result/siamese/evaluation.json
```

## 12. Ghi Chú Vận Hành

- Nếu thiếu `models/yoloe-11l-seg.pt`, pipeline sẽ fallback sang `models/yoloe-11s-seg.pt` nếu có.
- Tracker ưu tiên backend `kcf`, sau đó fallback `legacy_kcf`.
- `ml-mobileclip/` là dependency local để load `open_clip` khi chạy matcher `mobileclip2`.
- `data/`, `models/`, `preprocessed_data/`, `result/` là local artifacts, thường được ignore khỏi git.
