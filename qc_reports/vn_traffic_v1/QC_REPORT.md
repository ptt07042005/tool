# Báo cáo QC Dataset: `Vietnam Traffic Vehicle Detectio.v1i.yolo26.zip`

- **Người kiểm duyệt:** TV4 — QA & Annotation Lead
- **Kết luận QC:** **KHÔNG ĐẠT (REJECT) — Không được đưa trực tiếp bộ nhãn này vào tập Train hoặc Golden Val.**
- **Nguồn dataset (log cho TV1):**
  - Tên: `Vietnam Traffic Vehicle Detectio (v1)` — Workspace `phan-ky-dat`
  - URL: `https://universe.roboflow.com/phan-ky-dat/vietnam-traffic-vehicle-detectio/dataset/1`
  - License: `CC BY 4.0`
  - Số lượng: `756` ảnh (`train: 601`, `valid: 126`, `test: 29`)

---

## 1. Bảng tổng hợp kết quả kiểm định (756 ảnh / 5.380 nhãn)

| Hạng mục kiểm tra | Kết quả đo được | Mức độ | Ảnh hưởng khi train / chấm điểm |
|---|---|---|---|
| **Nhãn Bounding Box (5 cột)** | **339 dòng** trong **232 / 756 ảnh (30.7%)** | Nghiêm trọng (Chặn) | Notebook BTC (`train_and_export.ipynb`) báo lỗi **dừng ngay ở Bước 1** vì chỉ nhận polygon. |
| **Độ phủ 11 lớp cuộc thi** | **Chỉ có 5/11 lớp** (`bicycle: 7`, `bus: 163`, `car: 2738`, `motorcycle: 1644`, `truck: 828`) | Nghiêm trọng | Thiếu hẳn 6 lớp (`Other vehicle`, `Motorcyclist`, `Cyclist`, `Pedestrian`, `Sign`, `Traffic light`). Model sẽ học nhầm 6 lớp này là nền (background). |
| **Thứ tự Class ID** | Sắp xếp A→Z của Roboflow (`0: bicycle, 1: bus, 2: car, 3: motorcycle, 4: truck`) | Nghiêm trọng | Lệch hoàn toàn với ID cố định `0..10` của BTC. |
| **Luật gán `Motorcyclist (5)`** | **Sai quy ước:** 1.644 nhãn `motorcycle` chủ yếu là xe đang chạy nhưng **chỉ vẽ xe, bỏ sót người lái** | Nghiêm trọng | Trái luật BTC (`5 = Motorcyclist` bắt buộc 1 mask gộp cả xe + người ngồi trên xe). |
| **Lỗi vẽ đè mask (Overlap)** | **279 cặp** chồng lấn (`≥15%`) trên **172 / 756 ảnh (22.8%)**; trong đó **179 cặp đè nặng ≥50%** | Nặng | Vi phạm nguyên tắc 2 của BTC (*Mask không chồng lên nhau*). |
| **Mask quá nhỏ (`< 64 px`)** | **584 / 5.041 polygon (11.6%)** có diện tích `< 64 px` (`595` cái cạnh ngắn `< 1.25%`) | Trung bình | Dưới ngưỡng `MIN_GT_AREA_PX = 64.0`, bị hệ thống chấm bỏ qua. |
| **Chất lượng ảnh (Letterbox)** | **756 / 756 ảnh (100%)** bị chèn viền đen trên/dưới | Trung bình | Ảnh `640×640` nhưng chiều cao nội dung thật chỉ còn **360–370 px** (mất ~42% diện tích điểm ảnh), mờ biển báo & đèn giao thông. |
| **Ảnh rác / ngoài domain** | Có ảnh **màn hình TV/đồ họa** (`test01_00000`), **lưới 20 thumbnail YouTube** (`test01_00049`), **khung MC VOV** (`val01_00010`) | Nặng | Vi phạm quy tắc không gán vật trên màn hình/áp phích/ảnh ghép. |
| **Lỗi gán sai vật thể / sót lớn** | Gán nhầm **nắp capo xe gắn camera** thành `Car` (`train02_00045`); bỏ sót hẳn **2 người đi bộ + biển cấm đi ngược chiều to ngay giữa ảnh** (`train02_00176`) | Nặng | Gây báo nhầm (FP) vào chính xe tự lái và bỏ sót nặng (FN) ở lớp `Pedestrian` / `Sign`. |
| **Trùng lặp ảnh (dHash ≤ 2)** | **64 cặp trùng y hệt**, **154 cặp gần trùng** *(rò rỉ `train ↔ valid`: 0)* | Trung bình | Gây lặp frame video liên tiếp nếu không dedup trước khi train. |

---

## 2. Minh họa lỗi thực tế
* Tổng hợp 6 lỗi tiêu biểu (overlap nặng, nhãn bbox 5 cột, màn hình TV, lưới thumbnail YouTube, xe máy thiếu người lái): `qc_proof_errors.jpg`
* Tổng quan mẫu ngẫu nhiên: `preview_zip.jpg`
* Mẫu kiểm tra lớp `motorcycle`: `preview_moto.jpg`

---

## 3. Khuyến nghị xử lý cho nhóm (TV2 & TV3)
1. **Không sử dụng file nhãn `.txt` có sẵn** trong bộ zip này để train (kể cả v1).
2. **Nếu muốn giữ lại kho ảnh giao thông Việt Nam** từ bộ này:
   - Bước A (TV3): Lọc bỏ ảnh rác (khung TV, lưới thumbnail YouTube, khung MC), lọc trùng dHash (`64` ảnh trùng + `154` gần trùng), và **crop bỏ 2 thanh viền đen trên/dưới** (chú ý ưu tiên tìm nguồn video/ảnh gốc độ phân giải cao hơn thay vì ảnh đã bóp 360px).
   - Bước B (TV2): Chạy qua pipeline **Auto-Label đủ 11 lớp** (gộp chuẩn `Motorcyclist`/`Cyclist`).
   - Bước C (TV4): Nhận ảnh + nhãn nháp 11 lớp đẩy lên workspace chia batch cho cả nhóm sửa và duyệt chéo 100%.
3. **Lưu cho Slide thuyết trình (TV1):** Ghi nhận báo cáo QC này làm bằng chứng quy trình kiểm định đầu vào (Data Gate) của đội đã phát hiện và chặn sớm bộ public dataset lỗi trước khi làm hỏng mô hình.
