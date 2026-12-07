"""Build Segmented-variant split files from the Color splits.

PlantVillage publishes two variants of the same 54k photos: ``Color`` (leaf on
a lab background) and ``Segmented`` (background removed). Filenames are *not* a
mechanical rename between them: some classes carry a UUID prefix in one variant
and not the other, and some names were rewritten. Matching on filename
signature (uuid prefix + alphanumeric core) recovers the pairing for almost all
of them, and anything that cannot be matched confidently is reported rather
than silently dropped.

Usage::

    python -m src.build_segmented_splits
"""

from __future__ import annotations

import re
from pathlib import Path

from .data import load_config, resolve

UUID_RE = re.compile(r"^([0-9a-f]{8})-")


def signature(name: str) -> str:
    """Identity of a photo across variants: its alphanumeric core.

    The uuid prefix is deliberately ignored. It is *not* stable between
    Color and Segmented for every class - e.g. ``RS_Rust 2159`` keeps its
    text core but is given a fresh uuid in the Segmented variant - so
    matching on it would discard whole classes.
    """
    stem = name.rsplit(".", 1)[0]
    stem = re.sub(r"_final_masked$", "", stem)
    if UUID_RE.match(stem):
        stem = stem[37:]
    return re.sub(r"[^a-z0-9]", "", stem.lower())


def main() -> None:
    cfg = load_config()
    color_root = Path(resolve("data/raw/color"))
    seg_root = Path(resolve("data/raw/segmented"))

    index: dict[str, dict[str, str]] = {}
    for split in ("train", "test"):
        src = Path(resolve(cfg["dataset"][f"{split}_split"]))
        lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]

        out_lines, unmatched = [], []
        for rel in lines:
            parts = Path(rel).parts
            label, filename = parts[-2], parts[-1]
            want = signature(filename)

            # First try the exact stem with each known suffix.
            stem = filename.rsplit(".", 1)[0]
            candidates = [f"{stem}_final_masked.jpg", stem + ".jpg"]
            found = next((c for c in candidates if (seg_root / label / c).is_file()), None)

            if found is None:
                # Fall back to core-name matching, indexed once per class.
                if label not in index:
                    dirpath = seg_root / label
                    index[label] = {
                        signature(c.name): c.name
                        for c in dirpath.iterdir()
                    } if dirpath.is_dir() else {}
                found = index[label].get(want)

            if found is None:
                unmatched.append(rel)
                continue
            out_lines.append(f"{label}/{found}")

        dest = Path(resolve(f"data/splits/segmented_{split}.txt"))
        dest.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"{split}: {len(out_lines):,}/{len(lines):,} mapped -> {dest.name}")
        if unmatched:
            print(f"  !! {len(unmatched):,} unmatched, excluded from this variant:")
            for rel in unmatched[:10]:
                print(f"     {rel}")


if __name__ == "__main__":
    main()
