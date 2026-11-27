#!/usr/bin/env python3
"""
TV4 Tool 2: Full QA Audit + Auto-Remap (0..10 BTC order) + Clean Pack for TV5.

Checks everything required by TV4 & competition notebook (train_and_export.ipynb):
  1. Class schema & automatic remapping (e.g., Roboflow alphabetical A-Z -> BTC 0..10).
  2. Invalid 5-column bounding box lines, degenerate polygons, out-of-bounds coords.
  3. Tiny polygons (< 64 px area at 640 letterbox scale, or short edge < 1.25% long edge).
  4. Mask overlaps (raster pixel intersection >= 15% and severe >= 50% of smaller object).
  5. TV4-specific check: Pedestrian (8) overlapping/touching Motorcycle (4) or Bicycle (6)
     -> flags potential unmerged Motorcyclist (5) / Cyclist (7) errors!
  6. Letterbox black bars (> 20 px), exact & near duplicate frames (dHash Hamming <= 2),
     and train/val leakage.
  7. Class balance check (flags classes < 100 instances or imbalance ratio > 30).
  8. Generates QC_REPORT.md + qa_issues_preview.jpg + optional clean .zip ready for TV5!

Usage:
  python qa_and_pack.py --input <roboflow_or_team_zip_or_dir> --report-dir <out_dir> [--pack <clean_btc.zip>] [--drop-boxes] [--drop-tiny]
"""
import argparse
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

CLASSES = [
    "Car",
    "Bus",
    "Truck",
    "Other vehicle",
    "Motorcycle",
    "Motorcyclist",
    "Bicycle",
    "Cyclist",
    "Pedestrian",
    "Sign",
    "Traffic light",
]

CLASS_VI = {
    0: "Ô tô con",
    1: "Xe buýt / xe khách",
    2: "Xe tải",
    3: "Phương tiện khác",
    4: "Xe máy (không người)",
    5: "Xe máy (có người)",
    6: "Xe đạp (không người)",
    7: "Xe đạp (có người)",
    8: "Người đi bộ",
    9: "Biển báo",
    10: "Đèn giao thông",
}

CLASS_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
]

ALIASES = {
    "car": 0,
    "bus": 1,
    "truck": 2,
    "other vehicle": 3,
    "other_vehicle": 3,
    "other-vehicle": 3,
    "motorcycle": 4,
    "motorbike": 4,
    "motorcyclist": 5,
    "bicycle": 6,
    "bike": 6,
    "cyclist": 7,
    "pedestrian": 8,
    "person": 8,
    "sign": 9,
    "traffic sign": 9,
    "traffic_sign": 9,
    "traffic light": 10,
    "traffic_light": 10,
    "traffic-light": 10,
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_MAP = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
IMGSZ = 640
MIN_GT_AREA_PX = 64.0


def parse_yaml_names(yaml_path: Path | None) -> dict[int, str] | None:
    if not yaml_path or not yaml_path.is_file():
        return None
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", text, re.S)
    if m:
        items = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        return {i: name for i, name in enumerate(items)}
    lines = text.splitlines()
    in_names = False
    mapping = {}
    list_idx = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^names\s*:\s*$", stripped):
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t")):
                break
            m_kv = re.match(r"^(\d+)\s*:\s*(.+)$", stripped)
            m_li = re.match(r"^-\s*(.+)$", stripped)
            if m_kv:
                mapping[int(m_kv.group(1))] = m_kv.group(2).strip().strip("'\"")
            elif m_li:
                mapping[list_idx] = m_li.group(1).strip().strip("'\"")
                list_idx += 1
    return mapping if mapping else None


def build_remap(yaml_names: dict[int, str] | None) -> tuple[dict[int, int], list[str]]:
    unknowns = []
    if not yaml_names:
        return {i: i for i in range(len(CLASSES))}, unknowns
    remap = {}
    for old_id, name in yaml_names.items():
        key = name.strip().lower()
        if key in ALIASES:
            remap[old_id] = ALIASES[key]
        else:
            unknowns.append(f"{old_id}: {name}")
    return remap, unknowns


def dhash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def detect_split(rel_path: str) -> str:
    parts = [p.lower() for p in rel_path.replace("\\", "/").split("/")]
    for p in parts[:-1]:
        if p in SPLIT_MAP:
            return SPLIT_MAP[p]
    return "flat"


def collect_dataset(root: Path) -> list[tuple[str, Path, Path | None]]:
    images = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    labels_by_rel = {}
    labels_by_stem = {}
    for p in root.rglob("*.txt"):
        if p.name.lower() in {"readme.txt", "classes.txt", "train.txt", "val.txt", "test.txt"}:
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        labels_by_rel[rel] = p
        labels_by_stem.setdefault(p.stem, []).append(p)

    items = []
    for img in images:
        rel_img = str(img.relative_to(root)).replace("\\", "/")
        split = detect_split(rel_img)
        cand_rel = re.sub(r"(^|/)images/", r"\1labels/", rel_img)
        cand_rel = os.path.splitext(cand_rel)[0] + ".txt"
        lbl = labels_by_rel.get(cand_rel)
        if lbl is None:
            same_dir = img.with_suffix(".txt")
            if same_dir.is_file():
                lbl = same_dir
            elif img.stem in labels_by_stem:
                lbl = labels_by_stem[img.stem][0]
        items.append((split, img, lbl))
    return items


def check_unmerged_rider_bike(b_ped, b_bike) -> bool:
    """Heuristic: Pedestrian box intersects or sits directly above/touching an unridden bike."""
    px1, py1, px2, py2 = b_ped
    bx1, by1, bx2, by2 = b_bike
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    # Expand bike box slightly upward & horizontally where a rider sits
    ex1, ey1, ex2, ey2 = bx1 - 0.15 * bw, by1 - 0.65 * bh, bx2 + 0.15 * bw, by2 + 0.05 * bh
    ix1, iy1 = max(px1, ex1), max(py1, ey1)
    ix2, iy2 = min(px2, ex2), min(py2, ey2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    p_area = max(1.0, (px2 - px1) * (py2 - py1))
    b_area = max(1.0, bw * bh)
    return (inter / min(p_area, b_area)) >= 0.25


def run_qa(
    input_path: Path,
    report_dir: Path,
    pack_zip: Path | None = None,
    drop_boxes: bool = False,
    drop_tiny: bool = False,
    merge_test_to_train: bool = False,
):
    report_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="qa_gate_"))
    try:
        if input_path.is_file() and input_path.suffix.lower() == ".zip":
            src_root = tmp_dir / "extracted"
            with zipfile.ZipFile(input_path, "r") as z:
                z.extractall(src_root)
        elif input_path.is_dir():
            src_root = input_path
        else:
            raise FileNotFoundError(f"Input not found: {input_path}")

        yaml_candidates = list(src_root.rglob("data.yaml")) + list(src_root.rglob("data.yml"))
        yaml_names = parse_yaml_names(yaml_candidates[0]) if yaml_candidates else None
        remap, unknown_classes = build_remap(yaml_names)

        items = collect_dataset(src_root)
        if not items:
            raise RuntimeError("No images found in input!")

        splits_count = Counter()
        class_counts = Counter()
        class_img_counts = Counter()
        empty_labels = 0
        box_lines = 0
        poly_lines = 0
        bad_lines = 0
        out_of_bounds = 0
        tiny_area_640 = 0
        tiny_edge = 0
        overlap_pairs_15 = 0
        overlap_pairs_50 = 0
        letterboxed_imgs = 0

        files_with_box = []
        files_with_overlap = []
        files_unmerged_rider = []
        flagged_for_preview = []  # (priority, tag, img_path, boxes_list, polys_list)
        cleaned_records = []  # (split, img_path, clean_label_lines)
        hashes = []

        for split, img_path, lbl_path in items:
            splits_count[split] += 1
            bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bad_lines += 1
                continue
            h, w = bgr.shape[:2]
            scale_640 = IMGSZ / max(h, w)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            row_max = gray.max(axis=1)
            non_black = np.where(row_max > 10)[0]
            if len(non_black) > 0 and (non_black[-1] - non_black[0] + 1) < h - 20:
                letterboxed_imgs += 1
                crop_gray = gray[non_black[0] : non_black[-1] + 1, :]
            else:
                crop_gray = gray
            hashes.append((split, str(img_path.relative_to(src_root)), dhash64(crop_gray)))

            raw_txt = lbl_path.read_text(encoding="utf-8", errors="replace").strip() if (lbl_path and lbl_path.is_file()) else ""
            if not raw_txt:
                empty_labels += 1

            polys = []
            boxes = []
            clean_lines = []
            present_classes = set()
            has_box = False

            for line in raw_txt.splitlines():
                p = line.strip().split()
                if not p:
                    continue
                try:
                    old_cid = int(p[0])
                    vals = [float(x) for x in p[1:]]
                except ValueError:
                    bad_lines += 1
                    continue
                if old_cid not in remap:
                    bad_lines += 1
                    continue
                cid = remap[old_cid]

                if len(vals) == 4:
                    box_lines += 1
                    has_box = True
                    boxes.append((cid, vals))
                    if not drop_boxes:
                        clean_lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in vals))
                    continue

                if len(vals) < 6 or len(vals) % 2 != 0:
                    bad_lines += 1
                    continue

                if any(v < -1e-3 or v > 1.001 for v in vals):
                    out_of_bounds += 1
                    continue

                clipped = [min(1.0, max(0.0, v)) for v in vals]
                pts = np.array(clipped, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= w
                pts[:, 1] *= h
                x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
                x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
                short_edge = min(x_max - x_min, y_max - y_min)
                area_orig = float(cv2.contourArea(pts))
                area_640 = area_orig * (scale_640 ** 2)

                is_tiny = area_640 < MIN_GT_AREA_PX
                if is_tiny:
                    tiny_area_640 += 1
                if short_edge < 0.0125 * max(w, h):
                    tiny_edge += 1

                poly_lines += 1
                class_counts[cid] += 1
                present_classes.add(cid)
                polys.append((cid, pts.astype(np.int32), (x_min, y_min, x_max, y_max), area_orig))

                if not (drop_tiny and is_tiny):
                    clean_lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in clipped))

            for c in present_classes:
                class_img_counts[c] += 1
            if has_box:
                files_with_box.append(img_path.name)

            # Pairwise raster overlap + unmerged Pedestrian/Bike check
            img_ov = 0
            img_unmerged = 0
            n_p = len(polys)
            for i in range(n_p):
                c1, pts1, b1, a1 = polys[i]
                if a1 < 1.0:
                    continue
                for j in range(i + 1, n_p):
                    c2, pts2, b2, a2 = polys[j]
                    if a2 < 1.0:
                        continue
                    # Unmerged rider+bike heuristic
                    if (c1 == 8 and c2 in (4, 6)) or (c2 == 8 and c1 in (4, 6)):
                        bp, bb = (b1, b2) if c1 == 8 else (b2, b1)
                        if check_unmerged_rider_bike(bp, bb):
                            img_unmerged += 1
                    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    rx1, ry1 = max(0, int(ix1)), max(0, int(iy1))
                    rx2, ry2 = min(w, int(np.ceil(ix2))), min(h, int(np.ceil(iy2)))
                    rw, rh = rx2 - rx1, ry2 - ry1
                    if rw <= 0 or rh <= 0:
                        continue
                    m1 = np.zeros((rh, rw), dtype=np.uint8)
                    m2 = np.zeros((rh, rw), dtype=np.uint8)
                    cv2.fillPoly(m1, [pts1 - [rx1, ry1]], 1)
                    cv2.fillPoly(m2, [pts2 - [rx1, ry1]], 1)
                    inter = int(np.logical_and(m1, m2).sum())
                    if inter > 0:
                        ratio = inter / min(a1, a2)
                        if ratio >= 0.15:
                            overlap_pairs_15 += 1
                            img_ov += 1
                        if ratio >= 0.50:
                            overlap_pairs_50 += 1

            if img_ov > 0:
                files_with_overlap.append((img_path.name, img_ov))
            if img_unmerged > 0:
                files_unmerged_rider.append((img_path.name, img_unmerged))

            score = (100 if has_box else 0) + img_unmerged * 25 + img_ov * 10
            if score > 0:
                tags = []
                if has_box:
                    tags.append("BOX5")
                if img_unmerged:
                    tags.append(f"RIDER?x{img_unmerged}")
                if img_ov:
                    tags.append(f"OVx{img_ov}")
                flagged_for_preview.append((score, "+".join(tags), img_path, boxes, polys))

            cleaned_records.append((split, img_path, clean_lines))

        # Duplicate & train/val leakage check
        exact_dups = 0
        near_dups = 0
        leak_tv = 0
        for i in range(len(hashes)):
            s1, _, h1 = hashes[i]
            for j in range(i + 1, len(hashes)):
                s2, _, h2 = hashes[j]
                d = (h1 ^ h2).bit_count()
                if d <= 2:
                    if d == 0:
                        exact_dups += 1
                    else:
                        near_dups += 1
                    if {s1, s2} == {"train", "val"}:
                        leak_tv += 1

        # Class coverage & imbalance
        missing_classes = [CLASSES[i] for i in range(len(CLASSES)) if class_counts[i] == 0]
        low_classes = [f"{i}:{CLASSES[i]} ({class_counts[i]})" for i in range(len(CLASSES)) if 0 < class_counts[i] < 100]
        nonzero = [class_counts[i] for i in range(len(CLASSES)) if class_counts[i] > 0]
        imbalance = (max(nonzero) / min(nonzero)) if len(nonzero) >= 2 else 0.0

        # Render visual preview of up to 6 flagged images (or 6 sample images if zero errors!)
        flagged_for_preview.sort(key=lambda x: -x[0])
        preview_picks = flagged_for_preview[:6]
        preview_mode = "ERRORS"
        if not preview_picks:
            preview_mode = "CLEAN_SAMPLE"
            for _, img_path, _ in cleaned_records[:6]:
                preview_picks.append((0, "CLEAN", img_path, [], []))
            # Re-parse polys for clean sample preview
            re_picks = []
            for _, tag, img_path, _, _ in preview_picks:
                rec_lines = next(cl for _, p, cl in cleaned_records if p == img_path)
                bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                h, w = bgr.shape[:2]
                ps = []
                for l in rec_lines:
                    parts = l.split()
                    if len(parts) >= 7:
                        cid = int(parts[0])
                        pts = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(-1, 2)
                        pts[:, 0] *= w
                        pts[:, 1] *= h
                        ps.append((cid, pts.astype(np.int32), (0, 0, 0, 0), 0))
                re_picks.append((0, tag, img_path, [], ps))
            preview_picks = re_picks

        tiles = []
        for _, tag, img_path, boxes_l, polys_l in preview_picks:
            im = Image.open(img_path).convert("RGB")
            w, h = im.size
            draw = ImageDraw.Draw(im, "RGBA")
            for cid, pts, _, _ in polys_l:
                col = CLASS_COLORS[cid % len(CLASS_COLORS)]
                xy = [(int(x), int(y)) for x, y in pts]
                if len(xy) >= 3:
                    draw.polygon(xy, fill=col + (90,), outline=col + (255,))
                    draw.text((xy[0][0], max(0, xy[0][1] - 11)), f"{cid}:{CLASSES[cid]}", fill=col + (255,))
            for cid, vals in boxes_l:
                cx, cy, bw, bh = vals
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 255, 255), width=3)
                draw.text((x1 + 2, max(0, y1 - 12)), f"BOX:{CLASSES[cid]}", fill=(255, 0, 255, 255))
            im = im.resize((640, int(640 * h / w))) if w != 640 else im
            canvas = Image.new("RGB", (640, 480), (20, 20, 20))
            im.thumbnail((640, 452))
            canvas.paste(im, ((640 - im.width) // 2, 28 + (452 - im.height) // 2))
            cdraw = ImageDraw.Draw(canvas)
            cdraw.text((8, 6), f"[{tag}] {img_path.name[:45]}", fill=(255, 255, 100))
            tiles.append(canvas)

        preview_path = report_dir / "qa_preview.jpg"
        if tiles:
            cols = min(3, len(tiles))
            rows = (len(tiles) + cols - 1) // cols
            grid = Image.new("RGB", (640 * cols, 480 * rows), (15, 15, 15))
            for idx, t in enumerate(tiles):
                grid.paste(t, ((idx % cols) * 640, (idx // cols) * 480))
            grid.save(preview_path, quality=90)

        # Pass / Fail verdict
        fatal_issues = []
        if unknown_classes:
            fatal_issues.append(f"Lớp lạ không thuộc 11 lớp BTC: {unknown_classes}")
        if box_lines > 0 and not drop_boxes:
            fatal_issues.append(f"Có {box_lines} dòng nhãn hộp 5 cột trên {len(files_with_box)} ảnh")
        if out_of_bounds > 0:
            fatal_issues.append(f"Có {out_of_bounds} dòng tọa độ ngoài [0, 1]")
        if bad_lines > 0:
            fatal_issues.append(f"Có {bad_lines} dòng nhãn lỗi/hỏng")
        if missing_classes:
            fatal_issues.append(f"Thiếu {len(missing_classes)} lớp: {', '.join(missing_classes)}")
        if leak_tv > 0:
            fatal_issues.append(f"Rò rỉ train <-> val: {leak_tv} cặp ảnh trùng/gần trùng")

        verdict = "DAT (PASS)" if not fatal_issues else "CAN XU LY / KHONG DAT"

        # Write QC_REPORT.md
        md = [
            f"# Báo cáo QA tự động (TV4): `{input_path.name}`",
            "",
            f"- **Kết luận:** **{verdict}**",
            f"- **Tổng số ảnh:** `{len(items)}` (Splits: `{dict(splits_count)}`)",
            f"- **Tổng polygon hợp lệ:** `{poly_lines}` | **Ảnh rỗng (background):** `{empty_labels}`",
            f"- **Ánh xạ lớp áp dụng (Remap → BTC `0..10`):** `{remap}`",
            "",
            "## 1. Kết quả kiểm tra lỗi",
            "| Hạng mục | Số lượng | Ghi chú |",
            "|---|---:|---|",
            f"| Nhãn Bounding Box (5 cột) | `{box_lines}` dòng (`{len(files_with_box)}` ảnh) | Bắt buộc = 0 mới qua Bước 1 notebook BTC |",
            f"| Lỗi dòng hỏng / tọa độ ngoài `[0,1]` | `{bad_lines}` / `{out_of_bounds}` | Bắt buộc = 0 |",
            f"| Mask quá nhỏ (`< 64 px` ở thang 640) | `{tiny_area_640}` (`{tiny_edge}` cạnh `<1.25%`) | Bị hệ thống chấm bỏ qua |",
            f"| **Lỗi vẽ đè mask (Overlap ≥ 15%)** | `{overlap_pairs_15}` cặp (`{len(files_with_overlap)}` ảnh) | Trong đó `{overlap_pairs_50}` cặp đè nặng ≥ 50% |",
            f"| **Nghi quên gộp `Pedestrian + Bike`** | `{len(files_unmerged_rider)}` ảnh | Kiểm tra xem là người dắt xe hay quên gộp lớp `5`/`7` |",
            f"| Ảnh bị viền đen letterbox (`> 20 px`) | `{letterboxed_imgs}` / `{len(items)}` | Nên tắt Resize trên Roboflow để không mất độ phân giải |",
            f"| Trùng lặp dHash (`≤ 2`) / Rò rỉ Train↔Val | `{exact_dups}` trùng, `{near_dups}` gần trùng / Leak `{leak_tv}` | Cần Leak = 0 |",
            "",
            "## 2. Phân bố 11 lớp chuẩn BTC (`0..10`)",
            "| ID | Lớp | Tiếng Việt | Số instance | Số ảnh có lớp |",
            "|---:|---|---|---:|---:|",
        ]
        for i, name in enumerate(CLASSES):
            md.append(f"| `{i}` | `{name}` | {CLASS_VI[i]} | `{class_counts[i]}` | `{class_img_counts[i]}` |")
        md += [
            "",
            f"- **Tỉ lệ mất cân bằng (max/min lớp có nhãn):** `{imbalance:.1f}x`" + (" *(cảnh báo > 30x)*" if imbalance > 30 else ""),
        ]
        if low_classes:
            md.append(f"- **Lớp ít ví dụ (< 100):** {', '.join(low_classes)}")
        if files_unmerged_rider:
            md.append(f"- **Top ảnh nghi quên gộp `Pedestrian + Motorcycle/Bicycle`:** `{[x[0] for x in sorted(files_unmerged_rider, key=lambda x: -x[1])[:15]]}`")
        if files_with_overlap:
            md.append(f"- **Top ảnh vẽ đè mask nặng nhất:** `{[f'{n}({c})' for n, c in sorted(files_with_overlap, key=lambda x: -x[1])[:15]]}`")
        md.append(f"\n- **Ảnh xem nhanh ({preview_mode}):** `{preview_path.name}`")

        report_md = report_dir / "QC_REPORT.md"
        report_md.write_text("\n".join(md) + "\n", encoding="utf-8")

        # Optional clean packing for TV5 (exact BTC notebook layout + 0..10 data.yaml)
        if pack_zip:
            pack_zip.parent.mkdir(parents=True, exist_ok=True)
            has_split = any(s in ("train", "val") for s, _, _ in cleaned_records)
            written_names = set()
            with zipfile.ZipFile(pack_zip, "w", zipfile.ZIP_DEFLATED) as zout:
                names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
                if has_split:
                    yaml_out = f"path: .\ntrain: images/train\nval: images/val\nnames:\n{names_block}\n"
                else:
                    yaml_out = f"path: .\ntrain: images\nval: images\nnames:\n{names_block}\n"
                zout.writestr("data.yaml", yaml_out)

                for split, img_path, clean_lines in cleaned_records:
                    if split == "test" and not merge_test_to_train:
                        continue
                    target_split = "train" if (split == "test" and merge_test_to_train) else split
                    fname = img_path.name
                    stem, ext = os.path.splitext(fname)
                    idx = 1
                    key = (target_split, fname)
                    while key in written_names:
                        fname = f"{stem}_{idx}{ext}"
                        key = (target_split, fname)
                        idx += 1
                    written_names.add(key)
                    lname = os.path.splitext(fname)[0] + ".txt"

                    if has_split:
                        sub = target_split if target_split in ("train", "val") else "train"
                        zout.write(img_path, f"images/{sub}/{fname}")
                        zout.writestr(f"labels/{sub}/{lname}", "\n".join(clean_lines) + ("\n" if clean_lines else ""))
                    else:
                        zout.write(img_path, f"images/{fname}")
                        zout.writestr(f"labels/{lname}", "\n".join(clean_lines) + ("\n" if clean_lines else ""))

            print(f"[OK] Packed clean BTC zip for TV5: {pack_zip}")

        print(f"[QA] Verdict: {verdict}")
        print(f"[QA] Report saved: {report_md}")
        print(f"[QA] Preview saved: {preview_path}")
        print(f"[QA] Images={len(items)}, Polys={poly_lines}, Boxes={box_lines}, Overlaps={overlap_pairs_15}, UnmergedRiderSuspects={len(files_unmerged_rider)}, Tiny<64px={tiny_area_640}, LeakTV={leak_tv}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="TV4 QA Audit, Remap (0..10) & Clean Pack for TV5.")
    ap.add_argument("--input", "-i", required=True, help="Input .zip or folder")
    ap.add_argument("--report-dir", "-r", required=True, help="Output folder for QC_REPORT.md and qa_preview.jpg")
    ap.add_argument("--pack", "-p", default="", help="Optional path to write clean BTC-format .zip for TV5")
    ap.add_argument("--drop-boxes", action="store_true", help="Remove invalid 5-col box lines when packing")
    ap.add_argument("--drop-tiny", action="store_true", help="Remove polygons < 64px (at 640 scale) when packing")
    ap.add_argument("--merge-test-to-train", action="store_true", help="Merge test/ split into train/ when packing")
    args = ap.parse_args()
    run_qa(
        Path(args.input),
        Path(args.report_dir),
        pack_zip=Path(args.pack) if args.pack else None,
        drop_boxes=args.drop_boxes,
        drop_tiny=args.drop_tiny,
        merge_test_to_train=args.merge_test_to_train,
    )


if __name__ == "__main__":
    main()
