# Báo cáo QA tự động (TV4): `vn_autolabeled_v1_rf.zip`

- **Kết luận:** **DAT (PASS)**
- **Tổng số ảnh:** `520` (Splits: `{'train': 443, 'val': 77}`)
- **Tổng polygon hợp lệ:** `3034` | **Ảnh rỗng (background):** `0`
- **Ánh xạ lớp áp dụng (Remap → BTC `0..10`):** `{0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10}`

## 1. Kết quả kiểm tra lỗi
| Hạng mục | Số lượng | Ghi chú |
|---|---:|---|
| Nhãn Bounding Box (5 cột) | `0` dòng (`0` ảnh) | Bắt buộc = 0 mới qua Bước 1 notebook BTC |
| Lỗi dòng hỏng / tọa độ ngoài `[0,1]` | `0` / `0` | Bắt buộc = 0 |
| Mask quá nhỏ (`< 64 px` ở thang 640) | `2` (`70` cạnh `<1.25%`) | Bị hệ thống chấm bỏ qua |
| **Lỗi vẽ đè mask (Overlap ≥ 15%)** | `4` cặp (`4` ảnh) | Trong đó `2` cặp đè nặng ≥ 50% |
| **Nghi quên gộp `Pedestrian + Bike`** | `7` ảnh | Kiểm tra xem là người dắt xe hay quên gộp lớp `5`/`7` |
| Ảnh bị viền đen letterbox (`> 20 px`) | `0` / `520` | Nên tắt Resize trên Roboflow để không mất độ phân giải |
| Trùng lặp dHash (`≤ 2`) / Rò rỉ Train↔Val | `0` trùng, `0` gần trùng / Leak `0` | Cần Leak = 0 |

## 2. Phân bố 11 lớp chuẩn BTC (`0..10`)
| ID | Lớp | Tiếng Việt | Số instance | Số ảnh có lớp |
|---:|---|---|---:|---:|
| `0` | `Car` | Ô tô con | `1257` | `429` |
| `1` | `Bus` | Xe buýt / xe khách | `83` | `68` |
| `2` | `Truck` | Xe tải | `520` | `302` |
| `3` | `Other vehicle` | Phương tiện khác | `101` | `88` |
| `4` | `Motorcycle` | Xe máy (không người) | `167` | `109` |
| `5` | `Motorcyclist` | Xe máy (có người) | `391` | `170` |
| `6` | `Bicycle` | Xe đạp (không người) | `4` | `4` |
| `7` | `Cyclist` | Xe đạp (có người) | `7` | `7` |
| `8` | `Pedestrian` | Người đi bộ | `295` | `146` |
| `9` | `Sign` | Biển báo | `180` | `157` |
| `10` | `Traffic light` | Đèn giao thông | `29` | `21` |

- **Tỉ lệ mất cân bằng (max/min lớp có nhãn):** `314.2x` *(cảnh báo > 30x)*
- **Lớp ít ví dụ (< 100):** 1:Bus (83), 6:Bicycle (4), 7:Cyclist (7), 10:Traffic light (29)
- **Top ảnh nghi quên gộp `Pedestrian + Motorcycle/Bicycle`:** `['train01_00023.jpg', 'train01_00024.jpg', 'train01_00240.jpg', 'train02_00145.jpg', 'train02_00156.jpg', 'train02_00227.jpg', 'val01_00142.jpg']`
- **Top ảnh vẽ đè mask nặng nhất:** `['train01_00091.jpg(1)', 'train02_00159.jpg(1)', 'val01_00113.jpg(1)', 'val02_00012.jpg(1)']`

- **Ảnh xem nhanh (ERRORS):** `qa_preview.jpg`
