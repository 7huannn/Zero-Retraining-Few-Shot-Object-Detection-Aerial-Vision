# Few-shot Object Detection & Tracking từ Drone

Đưa vào khoảng 3 ảnh chụp một đồ vật, hệ thống tìm và bám đồ vật đó trong video drone. Không cần train lại cho vật mới, kể cả khi vật chỉ rộng vài chục pixel.

<p align="center"><img src="result/final_demo/demo_readme.gif" alt="Demo: áo phao, thùng carton và hộp đen được tìm thấy trong video drone" width="80%"></p>

Góc trái là ảnh mẫu, góc phải là vùng phát hiện được phóng to. Ba vật trong demo thuộc tập public test, không nằm trong dữ liệu dùng để chỉnh tham số.

## Kết quả

Đo trên 14 video có nhãn (7 lớp vật thể, mọi khung hình):

| | ST-IoU | Recall | Precision | Báo nhầm |
| --- | --- | --- | --- | --- |
| Bản cũ (YOLOE + KCF) | 0,167 | 0,374 | 0,313 | 20,3% |
| **Offline** (`predict.py`) | **0,687** | 0,904 | 0,932 | 1,5% |
| **Realtime** (`stream.py`) | **0,629** | 0,859 | 0,880 | 2,9% |

- **ST-IoU**: tổng IoU chia cho số khung hình có nhãn hoặc có dự đoán. Recall và precision tính ở IoU ≥ 0,3. Báo nhầm là tỉ lệ khung hình không có vật nhưng vẫn vẽ hộp.
- **Trên lớp vật thể chưa thấy**: ST-IoU là **0,684** (offline) và **0,606** (realtime). Bảng trên hơi cao hơn vì tham số được chỉnh trên chính 14 video này; hai số ở đây được đo bằng cách chỉnh lại từ đầu trên 6 lớp rồi chấm lớp còn lại (`scripts/cross_validate.py`).
- **Bản cũ** được đo trên mỗi khung hình thứ 75 và không có điểm cộng từ tracker, nên chỉ để tham khảo.
- **Số realtime trong bảng** tính từ đặc trưng đã lưu, chỉ dùng các khung hình quá khứ. Chạy `stream.py` thật trên 4 video đầy đủ cho kết quả tương đương (0,652 so với 0,656).
- **Tốc độ realtime**: 35–38 fps, độ trễ p95 khoảng 70 ms ở 1024×576 trên RTX 4060 Laptop 8 GB. Video gốc là 25 fps.

## Cách hoạt động

<p align="center"><img src="assets/pipeline.svg" alt="Sơ đồ pipeline" width="96%"></p>

1. **Tách vật khỏi ảnh mẫu** bằng BiRefNet, rồi dán vào khung hình của video ở cỡ 20–70 px. Nhờ vậy ảnh mẫu trông giống vật khi nhìn từ drone.
2. **Tìm ứng viên** bằng YOLOE với visual prompt, ở độ phân giải 1280 px, cứ 5 khung hình một lần (offline) hoặc 2 khung hình một lần (realtime).
3. **So ứng viên với ảnh mẫu** bằng MobileCLIP2.
4. **Bù chuyển động camera** bằng optical flow, để nối các phát hiện thành track ngay cả khi vật rất nhỏ.
5. **Chấp nhận hoặc loại cả track** thay vì từng khung hình. Bước này loại phần lớn báo nhầm lẻ tẻ. Ở chế độ realtime, ngưỡng chấp nhận tự điều chỉnh theo nền của video.

## Cài đặt

Đã thử trên Python 3.12 và 3.13. Nên có GPU NVIDIA và khoảng 8 GB RAM trống.

```bash
pip install -r requirements.txt
python scripts/download_weights.py
```

Hoặc dùng Docker (cần NVIDIA Container Toolkit để chạy GPU):

```bash
docker build -t fewshot-drone .
docker run --gpus all -v "$PWD/data:/app/data" -v "$PWD/result:/app/result" fewshot-drone \
  stream.py data/video.mp4 --support data/support --output result/out.mp4
```

## Sử dụng

**Realtime**, với file video, số thứ tự webcam hoặc địa chỉ RTSP:

```bash
python stream.py video.mp4 --support anh_mau/ --output result/out.mp4
python stream.py 0 --support anh_mau/ --show
```

**Offline**, chính xác hơn vì xem được cả video:

```bash
python predict.py --dataset data/public_test --output result/submission.json
```

```text
data/public_test/samples/<SampleID>/
├── drone_video.mp4
└── object_images/*.jpg
```

Đặc trưng của mỗi video được lưu trong `preprocessed_data/`, nên lần chạy sau chỉ mất vài giây.

**Chấm điểm** trên tập có nhãn (chạy `predict.py --dataset data/train` trước):

```bash
# offline
python evaluate.py

# realtime: cần đặc trưng dày hơn
python predict.py --dataset data/train --detect-every 2 --features preprocessed_data/train_every2 --output result/train_every2.json
python evaluate.py --causal --features preprocessed_data/train_every2
```

**Test**, không cần GPU hay weights: `python -m pytest tests`

## Train thêm detector (tùy chọn)

`training/` tạo dữ liệu few-shot tổng hợp: vật từ COCO được dán lên ảnh drone VisDrone. 14 video có nhãn không được dùng để train, chỉ để kiểm tra. Kết quả ở trên dùng weights gốc, chưa train thêm.

```bash
python -m training.prepare_data --help
python -m training.train --help
sbatch repo/training/job.slurm   # trên cụm Slurm
```

## Hạn chế

- Vật giống mẫu khi nhìn từ xa vẫn gây nhầm. Ví dụ, túi nilon ánh bạc bị nhận thành bình nước (`WaterBottle_0`, ST-IoU 0,438).
- Bù chuyển động camera giả định vật gần như đứng yên trên mặt đất. Vật di chuyển nhanh chưa được kiểm tra.
- Chế độ realtime bỏ lỡ vài khung hình đầu mỗi lần vật xuất hiện, vì cần ít nhất 2 lần phát hiện để xác nhận.
- Webcam và RTSP dùng chung mã với file video nhưng chưa được thử trên thiết bị thật.

## Giấy phép của thành phần bên ngoài

Ultralytics YOLOE dùng AGPL-3.0. MobileCLIP2, COCO và VisDrone có điều khoản riêng. Hãy kiểm tra các giấy phép này trước khi dùng cho mục đích thương mại.
