

# --------------- #
# !-- Imports --! #
# --------------- #

from oakley import *
Message.go_root()
import os, sys
sys.path.append(os.getcwd())

from mirix_rdi import *


# ---------------- #
# !-- Download --! #
# ---------------- #

jwst_download(
    pids = 3730,
    filters = "F1500W",
    targets = ["LHS 1140", "TOI 1468"],
    _from = "uncal",
    _to = "uncal",
    output_folder = "notebooks/data/rdi",
    mast_folder = "notebooks/data/mast",
    reprocess = True
)