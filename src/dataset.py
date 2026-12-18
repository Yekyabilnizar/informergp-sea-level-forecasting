"""Dataset configuration, selected with the environment variable IGP_DATASET.

  IGP_DATASET=2064 (default): data/PasutTJP.xlsx, 2,064 hours (2025-09-01 07:00 to 2025-11-26 06:00 WIB),
                              split train/val/test = 1600/232/232 hours (first submission and iterations 1-2).
  IGP_DATASET=2025          : data/PasutTJP_2025_perjam.xlsx, 8,753 hours (2025-01-01 07:00 to 2025-12-31 23:00 WIB),
                              split 70/15/15 % by target hour = 6127/1313/1313 hours (pre-registered in
                              docs/protocol_2025.md before any model was trained on this file).
Both files are hourly means of the BMKG 10-minute tide prediction (sheet "Hour", column EST, metres).
"""
import os

DATASET = os.environ.get("IGP_DATASET", "2064")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DATASET == "2025":
    PATH = os.path.join(_ROOT, "data", "PasutTJP_2025_perjam.xlsx")
    TRAIN_N, VAL_N, TEST_N = 6127, 1313, 1313
    START_WIB = "2025-01-01 07:00"
    BATCH = 128
elif DATASET == "2064":
    PATH = os.path.join(_ROOT, "data", "PasutTJP.xlsx")
    TRAIN_N, VAL_N, TEST_N = 1600, 232, 232
    START_WIB = "2025-09-01 07:00"   # first row = mean of 00:00-00:50 UTC (data/README.md)
    BATCH = 32
else:
    raise ValueError(f"unknown IGP_DATASET={DATASET}")
T1, T2, T3 = TRAIN_N, TRAIN_N + VAL_N, TRAIN_N + VAL_N + TEST_N
