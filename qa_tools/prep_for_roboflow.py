#!/usr/bin/env python3
"""
TV4 Tool 1: Prepare any YOLO-seg folder or .zip (from TV2/TV3) into a
Roboflow-ready .zip (train/images + train/labels + data.yaml with nc: 11)
so Roboflow imports 100% of polygon annotations cleanly.

Usage:
  python prep_for_roboflow.py --input <folder_or_zip> --output <out_zip_path>
"""
import argparse
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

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


def parse_yaml_names(yaml_path: Path) -> dict[int, str] | None:
    if not yaml_path or not yaml_path.is_file():
        return None
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    # Try inline list: names: ['a', 'b', ...]
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", text, re.S)
    if m:
        raw = m.group(1)
        items = [s.strip().strip("'\"") for s in raw.split(",") if s.strip()]
        return {i: name for i, name in enumerate(items)}
    # Try block mapping or block list under names:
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


def build_id_remap(yaml_names: dict[int, str] | None) -> dict[int, int]:
    if not yaml_names:
        return {i: i for i in range(len(CLASSES))}
    remap = {}
    for old_id, name in yaml_names.items():
        key = name.strip().lower()
        if key in ALIASES:
            remap[old_id] = ALIASES[key]
        else:
            raise ValueError(
                f"Unknown class '{name}' (id={old_id}) in data.yaml. "
                f"Expected one of: {CLASSES}"
            )
    return remap


def collect_pairs(root: Path) -> list[tuple[Path, Path | None]]:
    images = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    # Build label lookup by stem (and parent split awareness)
    labels_by_rel = {}
    labels_by_stem = {}
    for p in root.rglob("*.txt"):
        if p.name.lower() in {"readme.txt", "classes.txt", "train.txt", "val.txt"}:
            continue
        labels_by_rel[str(p.relative_to(root)).replace("\\", "/")] = p
        labels_by_stem.setdefault(p.stem, []).append(p)

    pairs = []
    for img in images:
        rel_img = str(img.relative_to(root)).replace("\\", "/")
        # Standard sibling labels dir
        cand_rel = re.sub(r"(^|/)images/", r"\1labels/", rel_img)
        cand_rel = os.path.splitext(cand_rel)[0] + ".txt"
        lbl = labels_by_rel.get(cand_rel)
        if lbl is None:
            same_dir = img.with_suffix(".txt")
            if same_dir.is_file():
                lbl = same_dir
            elif img.stem in labels_by_stem:
                lbl = labels_by_stem[img.stem][0]
        pairs.append((img, lbl))
    return pairs


def sanitize_label_text(
    text: str, remap: dict[int, int], drop_boxes: bool = True
) -> tuple[str, dict]:
    stats = {"polys": 0, "boxes_dropped": 0, "bad_dropped": 0, "clipped": 0}
    out_lines = []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            old_cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            stats["bad_dropped"] += 1
            continue
        if old_cid not in remap:
            stats["bad_dropped"] += 1
            continue
        new_cid = remap[old_cid]
        if len(coords) == 4:
            if drop_boxes:
                stats["boxes_dropped"] += 1
                continue
        if len(coords) < 6 or len(coords) % 2 != 0:
            stats["bad_dropped"] += 1
            continue
        if any(c < -1e-3 or c > 1.001 for c in coords):
            stats["bad_dropped"] += 1
            continue
        fixed = []
        for c in coords:
            if c < 0.0 or c > 1.0:
                stats["clipped"] += 1
                c = min(1.0, max(0.0, c))
            fixed.append(f"{c:.6f}")
        out_lines.append(f"{new_cid} " + " ".join(fixed))
        stats["polys"] += 1
    return "\n".join(out_lines) + ("\n" if out_lines else ""), stats


def prep_for_roboflow(input_path: Path, output_zip: Path, drop_boxes: bool = True):
    tmp_dir = Path(tempfile.mkdtemp(prefix="prep_rf_"))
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
        remap = build_id_remap(yaml_names)
        pairs = collect_pairs(src_root)
        if not pairs:
            raise RuntimeError("No images found in input!")

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        totals = {"images": 0, "polys": 0, "boxes_dropped": 0, "bad_dropped": 0, "empty": 0}
        seen_names = set()

        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            yaml_content = (
                "train: train/images\n"
                "val: train/images\n\n"
                f"nc: {len(CLASSES)}\n"
                f"names: {CLASSES!r}\n"
            )
            zout.writestr("data.yaml", yaml_content)

            for img_path, lbl_path in pairs:
                name = img_path.name
                stem = img_path.stem
                suffix = img_path.suffix.lower()
                # Avoid filename collision across subdirs
                idx = 1
                while name in seen_names:
                    name = f"{stem}_{idx}{suffix}"
                    idx += 1
                seen_names.add(name)
                lbl_name = os.path.splitext(name)[0] + ".txt"

                zout.write(img_path, f"train/images/{name}")
                if lbl_path and lbl_path.is_file():
                    raw_txt = lbl_path.read_text(encoding="utf-8", errors="replace")
                    clean_txt, st = sanitize_label_text(raw_txt, remap, drop_boxes=drop_boxes)
                    for k in ("polys", "boxes_dropped", "bad_dropped"):
                        totals[k] += st[k]
                else:
                    clean_txt = ""
                if not clean_txt.strip():
                    totals["empty"] += 1
                zout.writestr(f"train/labels/{lbl_name}", clean_txt)
                totals["images"] += 1

        print(f"[OK] Roboflow-ready zip created: {output_zip}")
        print(f"     Source data.yaml mapping: {yaml_names or 'default 0..10'}")
        print(f"     Remap applied: {remap}")
        print(
            f"     Images: {totals['images']} | Polygons: {totals['polys']} | "
            f"Empty/BG: {totals['empty']} | Boxes dropped: {totals['boxes_dropped']} | "
            f"Bad lines dropped: {totals['bad_dropped']}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Pack YOLO-seg data into Roboflow-ready zip (11 classes).")
    ap.add_argument("--input", "-i", required=True, help="Input folder or .zip")
    ap.add_argument("--output", "-o", required=True, help="Output Roboflow-ready .zip")
    ap.add_argument("--keep-boxes", action="store_true", help="Do not drop 5-col box lines")
    args = ap.parse_args()
    prep_for_roboflow(Path(args.input), Path(args.output), drop_boxes=not args.keep_boxes)


if __name__ == "__main__":
    main()
