"""
This script has been merged into move_unmatched_person_images.py.

Run that script instead:

    python vton/tryon/core/move_unmatched_person_images.py \\
        --dataset_v3_dir /iopsstor/scratch/cscs/dbartaula/human_gen/dataset_v3 \\
        --test_dir /iopsstor/scratch/cscs/dbartaula/backup/dataset_ultimate_test \\
        --dry_run
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from move_unmatched_person_images import main
main()
