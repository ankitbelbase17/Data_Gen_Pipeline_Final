"""
Rename try-on images (and their JSON sidecars) in dataset_ultimate_5
by stripping the trailing _correct / _incorrect label suffix.

Before: tryon_image/mh_000001_e01_mc00101_upper_incorrect.png
After:  tryon_image/mh_000001_e01_mc00101_upper.png

This makes tryon_image filenames match cloth_image filenames exactly.
Person and cloth images are left untouched.

Usage:
    python vton/tryon/core/rename_ultimate_5.py \
        --dataset_v3_dir /iopsstor/scratch/cscs/dbartaula/human_gen/dataset_v3

    # dry run (print what would be renamed, no actual changes):
    python vton/tryon/core/rename_ultimate_5.py \
        --dataset_v3_dir /iopsstor/scratch/cscs/dbartaula/human_gen/dataset_v3 \
        --dry_run
"""

import argparse
import os
import sys

_LABEL_SUFFIXES = ("_correct", "_incorrect")


def strip_label_suffix(stem: str) -> str:
    for suffix in _LABEL_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def rename_ultimate_5(dataset_v3_dir: str, dry_run: bool = False):
    u5_root = os.path.join(dataset_v3_dir, "dataset_ultimate_5")

    if not os.path.exists(u5_root):
        print(f"ERROR: dataset_ultimate_5 not found: {u5_root}")
        sys.exit(1)

    renamed  = 0
    skipped  = 0
    conflict = 0

    for diff in ["easy", "medium", "hard"]:
        for gender in ["male", "female"]:
            tryon_dir = os.path.join(u5_root, diff, gender, "tryon_image")
            if not os.path.exists(tryon_dir):
                continue

            for fname in sorted(os.listdir(tryon_dir)):
                stem, ext = os.path.splitext(fname)
                if ext not in (".png", ".json"):
                    continue

                new_stem = strip_label_suffix(stem)
                if new_stem == stem:
                    # No label suffix present — nothing to do
                    skipped += 1
                    continue

                old_path = os.path.join(tryon_dir, fname)
                new_path = os.path.join(tryon_dir, new_stem + ext)

                if os.path.exists(new_path):
                    print(f"  CONFLICT (target exists, skipping): {fname} → {new_stem + ext}")
                    conflict += 1
                    continue

                if dry_run:
                    print(f"  [DRY RUN] {diff}/{gender}/tryon_image/  {fname}  →  {new_stem + ext}")
                else:
                    os.rename(old_path, new_path)
                    print(f"  Renamed: {diff}/{gender}/tryon_image/  {fname}  →  {new_stem + ext}")

                renamed += 1

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Summary:")
    print(f"  Renamed   : {renamed}")
    print(f"  Skipped   : {skipped}  (no label suffix found)")
    print(f"  Conflicts : {conflict} (target already exists)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_v3_dir", type=str, required=True,
                        help="Root of dataset_v3; must contain dataset_ultimate_5/")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print what would be renamed without making changes")
    args = parser.parse_args()

    rename_ultimate_5(args.dataset_v3_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
