#!/usr/bin/env python3
"""
Builds d:\\Hackathon\\work_v1\\colab_v1_autolabel_and_train.ipynb by cloning
BTC's official train_and_export.ipynb (preserving ALL constants, SELFCHECK_BUNDLE,
and Steps 1..6) and inserting Step 0.5 (Teacher Ensemble Auto-Labeler for 520 clean
VN images + Optional COCO 2017 Traffic Booster with Multi-Rider Merger & Non-Overlap
Resolver). Also validates syntax & unit-tests the core post-processing logic locally.
"""
import ast
import copy
import json
from pathlib import Path

STARTER_NB = Path(r"d:\Hackathon\starter\train_and_export.ipynb")
OUT_NB = Path(r"d:\Hackathon\work_v1\colab_v1_autolabel_and_train.ipynb")

CELL_05_MD = """\
## Bước 0.5 (Tự động hóa trọn gói v1): Auto-Label 11 lớp cho 520 ảnh VN + Bổ sung COCO 2017 Traffic
Ô dưới chạy hoàn toàn tự động trên GPU Colab để tạo ra **Dataset v1 chuẩn 11 lớp BTC**:
1. **Nạp `vn_clean_images.zip`** (520 ảnh giao thông VN đã lọc rác, lọc trùng & cắt bỏ viền đen: `443 train` + `77 val`). Nếu file chưa có trên Drive, ô sẽ tự hiện nút tải lên từ máy tính.
2. **Teacher Ensemble Auto-Labeling (`yolo26x-seg.pt` + Open-Vocab `yoloe-26l-seg.pt`):**
   - `yolo26x-seg.pt` (COCO, `imgsz=960`): bắt sắc nét `Car`, `Bus`, `Truck`, `Motorcycle`, `Bicycle`, `Pedestrian`, `Traffic light`, `Sign (stop)`.
   - `yoloe-26l-seg.pt` (Open-Vocab, `imgsz=960`): bổ sung các lớp đặc thù Việt Nam mà COCO thiếu (`Sign` biển báo VN, `Other vehicle` ba gác/xích lô/rơ-moóc container/xe công trình, và bổ sung `Traffic light`).
   - **Bộ xử lý hậu kỳ chuẩn luật BTC:**
     * Tự động **gộp `person + motorcycle/bicycle` → 1 mask duy nhất** cho `5: Motorcyclist` / `7: Cyclist` (kể cả chở 2–3 người).
     * Tự lọc bỏ lỗi gán nhầm **nắp capo xe gắn camera** thành `Car`.
     * Tự xử lý **không chồng lấn mask (Non-Overlapping)** theo thứ tự trước–sau (Nguyên tắc 2 BTC).
     * Tự lọc bỏ mask nhỏ hơn `64 px` ở thang `640` và cạnh ngắn `< 1.25%` cạnh dài ảnh (Nguyên tắc 3 BTC).
3. **Xuất sẵn `vn_autolabeled_v1_rf.zip`** lên Drive để bạn nạp thẳng lên **Roboflow (`robotaxi-vn-seg`)** cho cả nhóm soát/sửa nâng cấp lên v2!
4. **Bổ sung Public Dataset COCO 2017 (`val2017`, CC BY 4.0 — bật sẵn `ADD_COCO_VAL2017 = True`)** chỉ vào tập **`train/`** (giữ nguyên **`val/` = 100% ảnh giao thông VN** để đo điểm trung thực!) và tự động ghi file `public_datasets_log.json` phục vụ Slide thuyết trình.
"""

CELL_05_CODE = r'''#@title Chạy Auto-Label 11 lớp (520 ảnh VN) + Bổ sung COCO 2017 Traffic Booster
import gc
import io
import json
import os
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

# ================= CẤU HÌNH BƯỚC 0.5 =================
VN_CLEAN_ZIP = "/content/drive/MyDrive/hackathon/vn_clean_images.zip"  #@param {type:"string"}
ADD_COCO_VAL2017 = True  #@param {type:"boolean"}
MAX_COCO_TRAIN_IMAGES = 1200  #@param {type:"integer"}
TEACHER_IMGSZ = 960
CONF_COCO_TEACHER = 0.28
CONF_OPEN_SIGN = 0.22
CONF_OPEN_OTHER = 0.25
CONF_OPEN_TL = 0.24
# =====================================================

AUTO_WORK = WORK / "auto_v1"
AUTO_WORK.mkdir(parents=True, exist_ok=True)
if DRIVE_OUTPUT_DIR:
    mount_drive_if_needed(DRIVE_OUTPUT_DIR)
    Path(DRIVE_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
if VN_CLEAN_ZIP.startswith("/content/drive"):
    mount_drive_if_needed(VN_CLEAN_ZIP)

vn_zip_path = Path(VN_CLEAN_ZIP)
if not vn_zip_path.is_file():
    if IN_COLAB:
        print(f"Không thấy {vn_zip_path}. Hãy tải file `vn_clean_images.zip` (từ d:\\Hackathon\\work_v1\\vn_clean_images.zip) lên đây:")
        from google.colab import files
        uploaded = files.upload()
        if not uploaded:
            raise NotebookError("Chưa tải lên vn_clean_images.zip!", "DATA")
        first_name = next(iter(uploaded.keys()))
        vn_zip_path = AUTO_WORK / first_name
        vn_zip_path.write_bytes(uploaded[first_name])
    else:
        raise NotebookError(f"Không tìm thấy {vn_zip_path}", "DATA")

vn_raw_dir = AUTO_WORK / "vn_clean_images"
if vn_raw_dir.exists():
    shutil.rmtree(vn_raw_dir)
with zipfile.ZipFile(vn_zip_path, "r") as z:
    z.extractall(vn_raw_dir)
print(f"Đã giải nén ảnh VN sạch: train={len(list((vn_raw_dir / 'train').glob('*.jpg')))}, val={len(list((vn_raw_dir / 'val').glob('*.jpg')))}")

# ---------- Core Competition Post-Processing Helpers ----------
def mask_bbox(m: np.ndarray):
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def is_ego_hood_car(mask: np.ndarray, h: int, w: int) -> bool:
    bb = mask_bbox(mask)
    if bb is None:
        return True
    x1, y1, x2, y2 = bb
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    # Bottom dashcam hood/dashboard strip falsely detected as a car
    if y1 >= 0.68 * h and y2 >= 0.96 * h and bw >= 0.55 * w and bh <= 0.35 * h:
        return True
    return False


def is_rider_on_bike(p_mask: np.ndarray, b_mask: np.ndarray, h: int, w: int) -> bool:
    p_bb = mask_bbox(p_mask)
    b_bb = mask_bbox(b_mask)
    if p_bb is None or b_bb is None:
        return False
    px1, py1, px2, py2 = p_bb
    bx1, by1, bx2, by2 = b_bb
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    p_area = int(p_mask.sum())
    b_area = int(b_mask.sum())
    if p_area < 16 or b_area < 16:
        return False

    # Reject absurd size mismatch (e.g. giant foreground person behind tiny distant bike)
    if p_area > 8.5 * b_area or b_area > 12.0 * p_area:
        return False

    # Direct pixel touch/overlap (with tiny 3px dilation for slight mask gap)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    b_dil = cv2.dilate(b_mask, k, iterations=1)
    inter_px = int(np.logical_and(p_mask > 0, b_dil > 0).sum())

    # Geometric riding relation: person center horizontally near bike, person top above bike bottom,
    # and person bottom intersects/sits inside bike vertical range
    p_cx = 0.5 * (px1 + px2)
    b_cx = 0.5 * (bx1 + bx2)
    horiz_ok = (bx1 - 0.30 * bw) <= p_cx <= (bx2 + 0.30 * bw) and abs(p_cx - b_cx) <= 0.85 * max(bw, pw)
    vert_ok = (py1 < by2) and (py2 >= by1 - 0.15 * bh) and (py2 <= by2 + 0.20 * bh)
    if not (horiz_ok and vert_ok):
        return False

    if inter_px > 0:
        return True
    # Slight vertical overlap in boxes even if raster gap > 2px
    ix1, iy1 = max(px1, bx1), max(py1, by1 - int(0.15 * bh))
    ix2, iy2 = min(px2, bx2), min(py2, by2)
    if ix2 > ix1 and iy2 > iy1:
        box_inter = (ix2 - ix1) * (iy2 - iy1)
        if box_inter / min(pw * ph, bw * bh) >= 0.12:
            return True
    return False


def merge_riders_and_bikes(instances: list[dict], h: int, w: int) -> list[dict]:
    """
    Input instances: list of {'cls': int (0..10), 'mask': uint8 (H,W) 0/1, 'conf': float}
    Merges ALL persons sitting on a motorcycle (4) -> Motorcyclist (5)
    and ALL persons sitting on a bicycle (6) -> Cyclist (7).
    """
    persons = [(i, inst) for i, inst in enumerate(instances) if inst["cls"] == 8]
    bikes = [(i, inst) for i, inst in enumerate(instances) if inst["cls"] in (4, 6)]
    others = [inst for inst in instances if inst["cls"] not in (4, 6, 8)]

    used_persons = set()
    merged_out = list(others)

    # Sort bikes larger/closer first so primary bikes claim their riders cleanly
    bikes.sort(key=lambda x: int(x[1]["mask"].sum()), reverse=True)

    for b_idx, b_inst in bikes:
        b_mask = b_inst["mask"].copy()
        matched_p = []
        for p_idx, p_inst in persons:
            if p_idx in used_persons:
                continue
            if is_rider_on_bike(p_inst["mask"], b_mask, h, w):
                matched_p.append((p_idx, p_inst))
        if matched_p:
            union_mask = b_mask.copy()
            confs = [b_inst["conf"]]
            for p_idx, p_inst in matched_p:
                used_persons.add(p_idx)
                union_mask = np.logical_or(union_mask > 0, p_inst["mask"] > 0).astype(np.uint8)
                confs.append(p_inst["conf"])
            new_cls = 5 if b_inst["cls"] == 4 else 7
            merged_out.append({"cls": new_cls, "mask": union_mask, "conf": float(np.mean(confs))})
        else:
            merged_out.append(b_inst)

    for p_idx, p_inst in persons:
        if p_idx not in used_persons:
            merged_out.append(p_inst)
    return merged_out


def mask_to_yolo_polygon(mask: np.ndarray, h: int, w: int, max_pts: int = 80) -> list[float] | None:
    """Convert binary mask to largest clean normalized polygon [x1, y1, ...]."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Choose largest contour (visible component); ignore tiny stray specks
    cnt = max(contours, key=cv2.contourArea)
    area_orig = float(cv2.contourArea(cnt))
    scale_640 = IMGSZ / max(h, w)
    if area_orig * (scale_640 ** 2) < MIN_GT_AREA_PX:
        return None
    x, y, bw, bh = cv2.boundingRect(cnt)
    if min(bw, bh) < 0.0125 * max(w, h):
        return None

    peri = cv2.arcLength(cnt, True)
    eps = 0.0018 * peri
    approx = cv2.approxPolyDP(cnt, eps, True)
    while len(approx) > max_pts and eps < 0.02 * peri:
        eps *= 1.35
        approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 3:
        return None
    pts = approx.reshape(-1, 2).astype(np.float32)
    coords = []
    for px, py in pts:
        nx = min(1.0, max(0.0, float(px) / w))
        ny = min(1.0, max(0.0, float(py) / h))
        coords.extend([nx, ny])
    return coords


def resolve_non_overlapping_and_format(instances: list[dict], h: int, w: int) -> list[str]:
    """
    Enforces BTC Rule 2 (non-overlapping masks) + Rule 3 (size >= 64px at 640 & short edge >= 1.25%).
    Priority: foreground objects (lower bottom edge y2, and smaller foreground classes) keep overlapping pixels.
    """
    # Class foreground bias: signs/lights/pedestrians/2-wheelers sit in front of buses/trucks/cars
    fg_bonus = {9: 0.35, 10: 0.35, 8: 0.20, 5: 0.15, 7: 0.15, 4: 0.12, 6: 0.12, 3: 0.05, 0: 0.0, 2: -0.05, 1: -0.08}
    scored = []
    for inst in instances:
        bb = mask_bbox(inst["mask"])
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        # Higher priority score = stays in front
        prio = (y2 / max(1.0, h)) + fg_bonus.get(inst["cls"], 0.0) + 0.05 * inst.get("conf", 0.5)
        scored.append((prio, inst))
    scored.sort(key=lambda x: x[0], reverse=True)

    occupied = np.zeros((h, w), dtype=np.uint8)
    lines = []
    for _, inst in scored:
        vis_mask = np.logical_and(inst["mask"] > 0, occupied == 0).astype(np.uint8)
        orig_area = int(inst["mask"].sum())
        vis_area = int(vis_mask.sum())
        if orig_area == 0 or vis_area < 24:
            continue
        # Skip if >85% occluded behind foreground object (usually duplicate detection)
        if vis_area / orig_area < 0.15:
            continue
        poly = mask_to_yolo_polygon(vis_mask, h, w)
        if poly is None:
            continue
        p_arr = np.array(poly, dtype=np.float32).reshape(-1, 2)
        p_arr[:, 0] *= w
        p_arr[:, 1] *= h
        cv2.fillPoly(occupied, [p_arr.astype(np.int32)], 1)
        lines.append(f"{inst['cls']} " + " ".join(f"{v:.6f}" for v in poly))
    return lines


def extract_ultralytics_instances(result, h: int, w: int, cls_map: dict[int, int], min_conf: float) -> list[dict]:
    out = []
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return out
    masks_data = result.masks.data.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy().astype(float)
    for m_raw, cid, conf in zip(masks_data, cls_ids, confs):
        if conf < min_conf or cid not in cls_map:
            continue
        mapped = cls_map[cid]
        m = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_LINEAR)
        m_bin = (m >= 0.5).astype(np.uint8)
        if m_bin.sum() < 16:
            continue
        if mapped == 0 and is_ego_hood_car(m_bin, h, w):
            continue
        out.append({"cls": mapped, "mask": m_bin, "conf": float(conf)})
    return out


# ---------- Load Teacher 1 (COCO YOLO26x-seg) & Teacher 2 (Open-Vocab YOLOE-seg) ----------
print("Đang nạp Teacher 1: yolo26x-seg.pt ...")
teacher_coco = YOLO("yolo26x-seg.pt")
COCO_TO_COMP = {
    0: 8,   # person -> Pedestrian (will merge into Motorcyclist/Cyclist if riding)
    1: 6,   # bicycle -> Bicycle (will merge into Cyclist if ridden)
    2: 0,   # car -> Car
    3: 4,   # motorcycle -> Motorcycle (will merge into Motorcyclist if ridden)
    5: 1,   # bus -> Bus
    7: 2,   # truck -> Truck
    9: 10,  # traffic light -> Traffic light
    11: 9,  # stop sign -> Sign
}

print("Đang nạp Teacher 2 (Open-Vocab): yoloe-26l-seg.pt ...")
OPEN_PROMPTS = [
    "traffic sign", "road sign", "street sign", "highway sign", "warning sign", "prohibition sign",  # -> 9 (Sign)
    "three-wheeled vehicle", "tuk-tuk", "cyclo", "rickshaw", "semi-trailer", "shipping container trailer",
    "cargo trailer", "excavator", "crane", "tractor", "construction vehicle", "forklift",            # -> 3 (Other vehicle)
    "traffic light", "traffic signal",                                                                # -> 10 (Traffic light)
]
OPEN_PROMPT_TO_COMP = {}
for idx_p, prompt in enumerate(OPEN_PROMPTS):
    if idx_p < 6:
        OPEN_PROMPT_TO_COMP[idx_p] = 9
    elif idx_p < 18:
        OPEN_PROMPT_TO_COMP[idx_p] = 3
    else:
        OPEN_PROMPT_TO_COMP[idx_p] = 10

teacher_open = None
for cand_w in ("yoloe-26l-seg.pt", "yoloe-11l-seg.pt"):
    try:
        m_open = YOLOE(cand_w)
        tpe = m_open.get_text_pe(OPEN_PROMPTS)
        m_open.set_classes(OPEN_PROMPTS, tpe)
        teacher_open = m_open
        print(f"Đã nạp thành công Teacher 2: {cand_w}")
        break
    except Exception as e:
        print(f"Không nạp được {cand_w}: {e}")


def filter_open_vocab_instances(open_insts: list[dict], existing_insts: list[dict], h: int, w: int) -> list[dict]:
    """Filter noisy billboard/duplicate detections from open-vocab teacher."""
    kept = []
    # Build quick masks of existing vehicles / lights / signs to avoid duplicating Teacher 1
    existing_veh = np.zeros((h, w), dtype=np.uint8)
    existing_tl_sign = np.zeros((h, w), dtype=np.uint8)
    for ex in existing_insts:
        if ex["cls"] in (0, 1, 2, 4, 5, 6, 7):
            existing_veh = np.logical_or(existing_veh > 0, ex["mask"] > 0).astype(np.uint8)
        elif ex["cls"] in (9, 10):
            existing_tl_sign = np.logical_or(existing_tl_sign > 0, ex["mask"] > 0).astype(np.uint8)

    for inst in open_insts:
        c = inst["cls"]
        m = inst["mask"]
        area = int(m.sum())
        bb = mask_bbox(m)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        bw, bh = x2 - x1 + 1, y2 - y1 + 1

        if c == 9:  # Sign: reject huge shop signs/billboards (> 4% of whole image) or weird super-wide banners
            if inst["conf"] < CONF_OPEN_SIGN:
                continue
            if area > 0.045 * h * w or (bw / max(1, bh) > 4.5):
                continue
            # Skip if already covered by existing sign/traffic light
            if np.logical_and(m > 0, existing_tl_sign > 0).sum() / area > 0.45:
                continue
        elif c == 10:  # Traffic light
            if inst["conf"] < CONF_OPEN_TL:
                continue
            if area > 0.03 * h * w:
                continue
            if np.logical_and(m > 0, existing_tl_sign > 0).sum() / area > 0.40:
                continue
        elif c == 3:  # Other vehicle: do not overwrite an already well-detected Car/Bus/Truck/Moto
            if inst["conf"] < CONF_OPEN_OTHER:
                continue
            if np.logical_and(m > 0, existing_veh > 0).sum() / area > 0.50:
                continue
        kept.append(inst)
    return kept


def autolabel_image_path(img_path: Path) -> list[str]:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return []
    h, w = bgr.shape[:2]
    res1 = teacher_coco.predict(bgr, imgsz=TEACHER_IMGSZ, conf=CONF_COCO_TEACHER, iou=0.55, verbose=False, device=DEVICE)[0]
    insts = extract_ultralytics_instances(res1, h, w, COCO_TO_COMP, CONF_COCO_TEACHER)
    if teacher_open is not None:
        res2 = teacher_open.predict(bgr, imgsz=TEACHER_IMGSZ, conf=min(CONF_OPEN_SIGN, CONF_OPEN_OTHER, CONF_OPEN_TL), iou=0.50, verbose=False, device=DEVICE)[0]
        raw_open = extract_ultralytics_instances(res2, h, w, OPEN_PROMPT_TO_COMP, min(CONF_OPEN_SIGN, CONF_OPEN_OTHER, CONF_OPEN_TL))
        insts.extend(filter_open_vocab_instances(raw_open, insts, h, w))
    merged = merge_riders_and_bikes(insts, h, w)
    return resolve_non_overlapping_and_format(merged, h, w)


# ---------- Auto-label all 520 clean Vietnamese images ----------
v1_dir = AUTO_WORK / "dataset_v1_btc"
if v1_dir.exists():
    shutil.rmtree(v1_dir)
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (v1_dir / sub).mkdir(parents=True, exist_ok=True)

vn_class_counts = Counter()
vn_total_imgs = {"train": 0, "val": 0}
for split in ("train", "val"):
    img_list = sorted((vn_raw_dir / split).glob("*.jpg"))
    print(f"Đang auto-label {len(img_list)} ảnh VN ({split})...")
    for idx, ip in enumerate(img_list, 1):
        lines = autolabel_image_path(ip)
        for l in lines:
            vn_class_counts[int(l.split()[0])] += 1
        shutil.copyfile(ip, v1_dir / "images" / split / ip.name)
        (v1_dir / "labels" / split / f"{ip.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        vn_total_imgs[split] += 1
        if idx % 100 == 0 or idx == len(img_list):
            print(f"  [{split}] {idx}/{len(img_list)} ảnh xong")

print("Phân bố 11 lớp trên 520 ảnh VN sau auto-label:")
for i, cname in enumerate(CLASSES):
    print(f"  {i:>2} ({cname:<14}): {vn_class_counts[i]}")

# Export Roboflow-ready zip of ALL 520 Vietnamese auto-labeled images (for team visual QA / v2 editing!)
rf_zip_path = AUTO_WORK / "vn_autolabeled_v1_rf.zip"
with zipfile.ZipFile(rf_zip_path, "w", zipfile.ZIP_DEFLATED) as zrf:
    zrf.writestr(
        "data.yaml",
        f"train: train/images\nval: valid/images\n\nnc: {len(CLASSES)}\nnames: {CLASSES!r}\n",
    )
    for split, rf_split in (("train", "train"), ("val", "valid")):
        for ip in sorted((v1_dir / "images" / split).glob("*.jpg")):
            lp = v1_dir / "labels" / split / f"{ip.stem}.txt"
            zrf.write(ip, f"{rf_split}/images/{ip.name}")
            zrf.write(lp, f"{rf_split}/labels/{lp.name}")
print(f"[OK] Đã tạo gói nạp thẳng Roboflow cho cả nhóm QA/sửa nhãn: {rf_zip_path} ({rf_zip_path.stat().st_size / 1e6:.1f} MB)")
if DRIVE_OUTPUT_DIR:
    shutil.copyfile(rf_zip_path, Path(DRIVE_OUTPUT_DIR) / rf_zip_path.name)
    print(f"Đã sao chép {rf_zip_path.name} sang {DRIVE_OUTPUT_DIR}")

# ---------- Optional Public Dataset Booster: COCO 2017 val2017 (CC BY 4.0) into TRAIN ONLY ----------
public_log = [
    {
        "name": "Vietnam Traffic Vehicle Detectio v1 (images only, cleaned & cropped, re-labeled 11 classes)",
        "url": "https://universe.roboflow.com/phan-ky-dat/vietnam-traffic-vehicle-detectio/dataset/1",
        "license": "CC BY 4.0",
        "images_used": vn_total_imgs["train"] + vn_total_imgs["val"],
        "split": f"train={vn_total_imgs['train']}, val={vn_total_imgs['val']} (Golden VN Val)",
        "mapping": "Re-labeled from scratch into 11 classes via Teacher Ensemble (yolo26x-seg + yoloe-26l-seg) + multi-rider merger + non-overlap resolver",
    }
]

if ADD_COCO_VAL2017 and MAX_COCO_TRAIN_IMAGES > 0:
    coco_dir = AUTO_WORK / "coco2017"
    coco_dir.mkdir(parents=True, exist_ok=True)
    val_zip = coco_dir / "val2017.zip"
    ann_zip = coco_dir / "annotations_trainval2017.zip"
    if not val_zip.is_file():
        print("Đang tải COCO 2017 val2017.zip (~778 MB)...")
        urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", val_zip)
    if not ann_zip.is_file():
        print("Đang tải COCO 2017 annotations (~241 MB)...")
        urllib.request.urlretrieve("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip)

    if not (coco_dir / "val2017").is_dir():
        with zipfile.ZipFile(val_zip, "r") as z:
            z.extractall(coco_dir)
    ann_json = coco_dir / "annotations" / "instances_val2017.json"
    if not ann_json.is_file():
        with zipfile.ZipFile(ann_zip, "r") as z:
            z.extract("annotations/instances_val2017.json", coco_dir)

    from pycocotools.coco import COCO

    coco = COCO(str(ann_json))
    COCO_CAT_TO_COMP = {1: 8, 2: 6, 3: 0, 4: 4, 6: 1, 8: 2, 10: 10, 13: 9}
    # Require >= 1 traffic vehicle/light/sign (skip indoor person-only photos)
    TRAFFIC_CATS = {2, 3, 4, 6, 8, 10, 13}
    RARE_CATS = {2, 4, 6, 8, 10, 13}

    cand_imgs = []
    for img_id in coco.getImgIds():
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], iscrowd=False))
        cat_set = {a["category_id"] for a in anns if a["category_id"] in COCO_CAT_TO_COMP}
        if not (cat_set & TRAFFIC_CATS):
            continue
        rare_score = len(cat_set & RARE_CATS) * 3 + len(cat_set)
        cand_imgs.append((rare_score, img_id, anns))

    # Prioritize images with rare traffic classes (bicycle, motorcycle, bus, truck, traffic light, stop sign)
    cand_imgs.sort(key=lambda x: (-x[0], x[1]))
    selected_coco = cand_imgs[:MAX_COCO_TRAIN_IMAGES]
    print(f"Đã chọn {len(selected_coco)} ảnh giao thông từ COCO 2017 val2017 để bổ sung vào TRAIN (giữ nguyên VAL = 100% ảnh VN)...")

    coco_counts = Counter()
    coco_added = 0
    for idx_c, (_, img_id, anns) in enumerate(selected_coco, 1):
        info = coco.loadImgs([img_id])[0]
        src_img = coco_dir / "val2017" / info["file_name"]
        if not src_img.is_file():
            continue
        h, w = int(info["height"]), int(info["width"])
        insts = []
        for a in anns:
            cid_coco = a["category_id"]
            if cid_coco not in COCO_CAT_TO_COMP:
                continue
            if not a.get("segmentation") or isinstance(a["segmentation"], dict):
                continue
            m = coco.annToMask(a).astype(np.uint8)
            if m.sum() < 16:
                continue
            insts.append({"cls": COCO_CAT_TO_COMP[cid_coco], "mask": m, "conf": 0.99})

        # Supplement missing Sign (9) & Other vehicle (3) on COCO traffic images using Teacher 2
        if teacher_open is not None:
            bgr = cv2.imread(str(src_img))
            if bgr is not None:
                res2 = teacher_open.predict(bgr, imgsz=640, conf=0.28, iou=0.50, verbose=False, device=DEVICE)[0]
                raw_open = extract_ultralytics_instances(res2, h, w, OPEN_PROMPT_TO_COMP, 0.28)
                # Only add Sign (9) and Other vehicle (3) from Teacher 2 (keep COCO GT for traffic lights/vehicles)
                raw_open = [x for x in raw_open if x["cls"] in (3, 9)]
                insts.extend(filter_open_vocab_instances(raw_open, insts, h, w))

        merged = merge_riders_and_bikes(insts, h, w)
        lines = resolve_non_overlapping_and_format(merged, h, w)
        if not lines:
            continue
        dst_stem = f"coco2017_{img_id:012d}"
        shutil.copyfile(src_img, v1_dir / "images" / "train" / f"{dst_stem}.jpg")
        (v1_dir / "labels" / "train" / f"{dst_stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for l in lines:
            coco_counts[int(l.split()[0])] += 1
        coco_added += 1
        if idx_c % 250 == 0 or idx_c == len(selected_coco):
            print(f"  [COCO] {idx_c}/{len(selected_coco)} xong (đã thêm {coco_added} ảnh)")

    print("Phân bố 11 lớp bổ sung từ COCO 2017:")
    for i, cname in enumerate(CLASSES):
        print(f"  {i:>2} ({cname:<14}): {coco_counts[i]}")

    public_log.append({
        "name": "COCO 2017 (val2017 traffic subset)",
        "url": "https://cocodataset.org/",
        "license": "CC BY 4.0",
        "images_used": coco_added,
        "split": "train only (0 images in val)",
        "mapping": "car->0, bus->1, truck->2, motorcycle+person->5 (Motorcyclist) else 4, bicycle+person->7 (Cyclist) else 6, person->8, stop_sign+YOLOE_sign->9, traffic_light->10, YOLOE_other_vehicle->3",
    })

# Free Teacher GPU memory before training YOLO26n-seg!
del teacher_coco
if teacher_open is not None:
    del teacher_open
gc.collect()
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Save public_datasets_log.json & archive dataset_v1_btc.zip for reproducibility
log_path = AUTO_WORK / "public_datasets_log.json"
log_path.write_text(json.dumps(public_log, indent=2, ensure_ascii=False), encoding="utf-8")
DATASET_PATH = str(v1_dir)
print(f"\n[SẴN SÀNG] DATASET_PATH = {DATASET_PATH}")
print("Hãy chạy tiếp Bước 1 -> Bước 6 ngay bên dưới để kiểm tra dữ liệu, train YOLO26n-seg, xuất submission.zip và run_report.json!")
if DRIVE_OUTPUT_DIR:
    shutil.copyfile(log_path, Path(DRIVE_OUTPUT_DIR) / log_path.name)
    v1_zip = Path(DRIVE_OUTPUT_DIR) / "dataset_v1_btc.zip"
    with zipfile.ZipFile(v1_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for p in sorted(v1_dir.rglob("*")):
            if p.is_file():
                zout.write(p, p.relative_to(v1_dir).as_posix())
    print(f"Đã lưu bản sao tái lập {v1_zip} và public_datasets_log.json lên Drive!")
'''


def test_core_logic_locally():
    """Verify AST syntax and run unit tests on rider-bike merge, ego-hood filter, and non-overlap resolver."""
    ast.parse(CELL_05_CODE)
    print("[TEST] AST syntax check of CELL_05_CODE: OK")

    # Extract pure helper functions into a sandbox namespace (without importing ultralytics)
    import cv2
    import numpy as np

    lines = CELL_05_CODE.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("def mask_bbox"))
    end = next(i for i, l in enumerate(lines) if l.startswith("def extract_ultralytics_instances"))
    helper_src = "\n".join(lines[start:end])
    ns = {"cv2": cv2, "np": np, "IMGSZ": 640, "MIN_GT_AREA_PX": 64.0}
    exec(helper_src, ns)

    # Unit Test 1: Multi-rider motorbike (2 persons + 1 motorcycle -> 1 Motorcyclist, 0 Pedestrians, 0 Motorcycles)
    h, w = 360, 640
    m_bike = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_bike, (200, 200), (260, 270), 1, -1)
    m_p1 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_p1, (205, 140), (245, 230), 1, -1)  # Driver sitting on bike
    m_p2 = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_p2, (230, 145), (262, 225), 1, -1)  # Passenger behind driver
    m_walk = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_walk, (420, 150), (460, 260), 1, -1)  # Separate pedestrian far away

    insts = [
        {"cls": 4, "mask": m_bike, "conf": 0.9},
        {"cls": 8, "mask": m_p1, "conf": 0.85},
        {"cls": 8, "mask": m_p2, "conf": 0.80},
        {"cls": 8, "mask": m_walk, "conf": 0.90},
    ]
    merged = ns["merge_riders_and_bikes"](insts, h, w)
    cls_sorted = sorted(x["cls"] for x in merged)
    assert cls_sorted == [5, 8], f"Expected [5, 8], got {cls_sorted}"
    print("[TEST] Multi-rider Motorcyclist merge (kẹp 2 + 1 pedestrian): OK ->", cls_sorted)

    # Unit Test 2: Ego-car hood filter
    m_hood = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_hood, (0, 280), (639, 359), 1, -1)
    assert ns["is_ego_hood_car"](m_hood, h, w) is True
    m_car = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_car, (100, 150), (280, 260), 1, -1)
    assert ns["is_ego_hood_car"](m_car, h, w) is False
    print("[TEST] Ego-vehicle hood filter: OK")

    # Unit Test 3: Non-overlapping mask resolution + YOLO-seg formatting
    m_bus = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(m_bus, (150, 80), (350, 250), 1, -1)  # Bus behind motorcyclist
    merged.append({"cls": 1, "mask": m_bus, "conf": 0.92})
    yolo_lines = ns["resolve_non_overlapping_and_format"](merged, h, w)
    assert len(yolo_lines) == 3, f"Expected 3 non-overlapping instances, got {len(yolo_lines)}"
    # Verify zero pixel overlap between rendered output polygons
    canvas = np.zeros((h, w), dtype=np.int32)
    for l in yolo_lines:
        parts = l.split()
        assert len(parts) >= 7 and (len(parts) - 1) % 2 == 0
        pts = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(-1, 2)
        assert pts.min() >= 0.0 and pts.max() <= 1.0
        pts[:, 0] *= w
        pts[:, 1] *= h
        m_out = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m_out, [pts.astype(np.int32)], 1)
        overlap_px = int(np.logical_and(canvas > 0, m_out > 0).sum())
        area_px = max(1, int(m_out.sum()))
        # Only 1-px inclusive fillPoly contour seam is possible (< 3% of object area)
        assert overlap_px / area_px < 0.03, f"Unexpected polygon overlap: {overlap_px}/{area_px} px"
        canvas += m_out
    print("[TEST] Non-overlap mask resolution & YOLO-seg polygon export: OK")


def build_notebook():
    nb = json.loads(STARTER_NB.read_text(encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])

    # Update Cell 6 (Parameters) cleanly: TEAM_ID = 27, DRIVE_OUTPUT_DIR, EPOCHS=60, REMOVE_LEAKAGE_FROM_TRAIN=True
    p_src = "".join(cells[6]["source"])
    p_src = p_src.replace("TEAM_ID = -1", "TEAM_ID = 27")
    p_src = p_src.replace('DRIVE_OUTPUT_DIR = ""', 'DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/hackathon/runs_v1"')
    p_src = p_src.replace("REMOVE_LEAKAGE_FROM_TRAIN = False", "REMOVE_LEAKAGE_FROM_TRAIN = True")
    cells[6]["source"] = [line + "\n" for line in p_src.splitlines()]

    # Update Cell 14 (Step 3 Training — BTC explicitly says "bạn được sửa tự do")
    # Enable safe, proven segmentation args (AdamW, cos_lr, close_mosaic=10, copy_paste=0.15, hsv, scale, fliplr)
    t_src = "".join(cells[14]["source"])
    t_src = t_src.replace(
        '    # optimizer="AdamW", lr0=0.002, cos_lr=True, freeze=10, close_mosaic=10,\n'
        '    # mosaic=1.0, mixup=0.1, copy_paste=0.1, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=5, translate=0.1, scale=0.5, fliplr=0.5,',
        '    optimizer="AdamW", lr0=0.002, cos_lr=True, close_mosaic=10,\n'
        '    mosaic=1.0, mixup=0.05, copy_paste=0.15, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5,',
    )
    cells[14]["source"] = [line + "\n" for line in t_src.splitlines()]

    # Insert Step 0.5 (Markdown + Code) right AFTER Cell 8 (Step 0 code) and BEFORE Cell 9 (Step 1 markdown)
    new_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in CELL_05_MD.splitlines()],
    }
    new_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": [line + "\n" for line in CELL_05_CODE.splitlines()],
    }
    cells = cells[:9] + [new_md, new_code] + cells[9:]

    # Validate syntax of every code cell in the final notebook
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))

    nb["cells"] = cells
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Built validated 1-click notebook: {OUT_NB} ({len(cells)} cells, {OUT_NB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    test_core_logic_locally()
    build_notebook()
