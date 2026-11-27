# AIInAction RoboTaxi Data-Centric Competition — QA & Auto-Label Toolkit (Team 22)

Bộ công cụ xử lý dữ liệu, gán nhãn nháp 11 lớp (Teacher Ensemble), kiểm duyệt chất lượng tự động (QA Gate) và báo cáo kiểm định cho bài toán **Instance Segmentation giao thông Việt Nam** (`yolo26n-seg`, `imgsz=640`, `TEAM_ID = 27`).

## 1. Bảng 11 lớp cố định (`0..10`)
| ID | Class | Tiếng Việt | Ghi chú luật BTC |
|---:|---|---|---|
| `0` | `Car` | Ô tô con | Gồm cả xe 9–15 chỗ, bán tải, taxi, xe điện du lịch (golf cart) |
| `1` | `Bus` | Xe buýt / xe khách | Từ 16 chỗ trở lên |
| `2` | `Truck` | Xe tải | Đầu kéo container chỉ lấy **phần cabin đầu kéo** |
| `3` | `Other vehicle` | Phương tiện khác | Ba gác, xích lô, xe công trình, **rơ-moóc / container kéo theo** |
| `4` | `Motorcycle` | Xe máy (không người) | Đang đỗ hoặc đang dắt (người dắt tách thành `Pedestrian`) |
| `5` | `Motorcyclist` | Xe máy (có người) | **1 mask duy nhất** gộp cả xe + toàn bộ người ngồi trên xe |
| `6` | `Bicycle` | Xe đạp (không người) | Đang đỗ hoặc đang dắt |
| `7` | `Cyclist` | Xe đạp (có người) | **1 mask duy nhất** gộp cả xe đạp + người đi |
| `8` | `Pedestrian` | Người đi bộ | Không ngồi trên phương tiện |
| `9` | `Sign` | Biển báo giao thông | **Chỉ lấy mặt biển, bỏ cột**; không gán biển quảng cáo/cửa hàng |
| `10` | `Traffic light` | Đèn giao thông | **Lấy cả hộp đèn**, không chỉ bóng sáng |

Chi tiết đầy đủ xem tại [`starter/labeling_guideline.md`](starter/labeling_guideline.md).

---

## 2. Cấu trúc thư mục
```text
├── qa_tools/
│   ├── prep_for_roboflow.py          # Chuẩn hóa folder/zip YOLO-seg -> zip chuẩn Roboflow (nc: 11)
│   └── qa_and_pack.py                # Cổng QA tự động: remap ID A-Z -> 0..10 BTC, bắt lỗi & đóng gói cho TV5
├── work_v1/
│   ├── build_colab_v1.py             # Full code Teacher Ensemble (yolo26x-seg + yoloe-26l-seg),
│   │                                 # Multi-Rider Merger (5/7), Ego-Hood Filter, Non-Overlap Mask Resolver
│   ├── colab_v1_autolabel_and_train.ipynb   # Notebook Colab 1-click trọn gói (dựa trên starter BTC)
│   ├── vn_clean_summary.json         # Thống kê lọc sạch 756 -> 520 ảnh VN
│   └── from_colab/
│       ├── public_datasets_log.json  # Kê khai Public Datasets (tên, URL, license, mapping) cho Slide
│       └── run_report_v1.json        # Báo cáo tái lập & bảng AP từng lớp Baseline v1
├── qc_reports/
│   ├── vn_traffic_v1/                # Báo cáo & ảnh bằng chứng QC Reject bộ raw Roboflow 5 lớp
│   └── vn_autolabeled_v1/            # Báo cáo QA + ảnh audit 4 lớp hiếm (Sign, Other vehicle, Bicycle/Cyclist, Traffic light)
├── starter/
│   ├── labeling_guideline.md         # Quy tắc gán nhãn chính thức BTC
│   └── train_and_export.ipynb        # Notebook gốc của BTC
└── ai20k.txt                         # Kế hoạch phân công nhóm
```

---

## 3. Cách dùng nhanh các script QA

Yêu cầu: Python 3.10+, `opencv-python`, `numpy`, `pillow`.

### A. Chuẩn bị batch nhãn nháp để nạp lên Roboflow (nhận đủ 100% nhãn)
```bash
python qa_tools/prep_for_roboflow.py -i <folder_hoac_zip_tu_TV2> -o <out_roboflow.zip>
```

### B. Kiểm duyệt QA toàn diện + Tự remap ID `0..10` BTC + Đóng gói sạch cho TV5
```bash
python qa_tools/qa_and_pack.py \
  -i <zip_export_tu_roboflow_hoac_folder> \
  -r qc_reports/batch_check \
  -p dataset_clean_btc.zip \
  --drop-boxes --drop-tiny
```
Script tự động kiểm tra:
- Lệch thứ tự Class ID (tự remap thứ tự A–Z của Roboflow về đúng `0..10` BTC).
- Nhãn hộp 5 cột (INVALID), polygon hỏng, tọa độ ngoài `[0, 1]`.
- Mask quá nhỏ (`< 64 px` ở thang `640` — ngưỡng `MIN_GT_AREA_PX` của hệ thống chấm).
- **Mask vẽ đè nhau (Overlap ≥ 15% & ≥ 50%)**.
- **Nghi vấn quên gộp `Pedestrian (8)` + `Motorcycle (4)` / `Bicycle (6)`** thành `5` / `7`.
- Trùng lặp ảnh (dHash Hamming ≤ 2) & rò rỉ `train ↔ val`.
- Xuất kèm `QC_REPORT.md` và ảnh ghép `qa_preview.jpg`.

---

## 4. Tóm tắt Baseline v1 & Các lỗi trọng tâm cần xử lý khi xây tool v2
* **Val thuần VN (77 ảnh, 0% leakage):** `Score = 24.96` (`mAP50 = 38.46`) — mạnh ở `Truck (56.0%)`, `Bus (52.4%)`, `Motorcyclist (48.1%)`, `Car (34.7%)`.
* **Các lỗi QA phát hiện được trong `qc_reports/vn_autolabeled_v1/rare_class_audit/` (ưu tiên fix trong tool v2):**
  1. `Sign (8.5%)`: ~40% nhãn auto-label bị nhận nhầm logo kênh YouTube góc trên-phải (`VOV GIAO THÔNG`, `CAMERA Giao thông`), thanh Subscribe và biển hiệu cửa hàng → cần ROI watermark filter + lọc shop sign.
  2. `Other vehicle (7.2%)`: Open-vocab prompt quá rộng gây ~85% False Positive (cột điện, dải phân cách, cửa cuốn...) → cần siết prompt/nguồn dữ liệu thật (ba gác, xích lô, rơ-moóc container, xe công trình).
  3. `Bicycle (0.0%)` / `Cyclist` / `Traffic light (8.1%)`: Thiếu mẫu góc nhìn VN và có 2 trường hợp nhận nhầm gương chiếu hậu xe máy thành `Bicycle`.

> **Lưu ý bảo mật:** File checkpoint (`*.pt`, `*.onnx`, `submission*.zip`) và các file `.zip` dữ liệu lớn đã được chặn trong `.gitignore` (tránh nặng repo và tránh vi phạm luật chống trùng checkpoint của BTC).
