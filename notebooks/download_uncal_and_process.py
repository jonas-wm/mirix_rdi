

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

N_FIRST_SKIP = 6
N_LAST_SKIP = 0 # LHS and TOI have 36 and 31 respectively

steps = get_steps_dict(filters="F1500W")

steps["ramp_fit"]["firstgroup"] = N_FIRST_SKIP
# steps["rampfit"]["lastgroup"] = 


jwst_download(
    pids = 3730,
    filters = "F1500W",
    targets = ["LHS 1140", "TOI 1468"],
    _from = "uncal",
    _to = "cal",
    output_folder = f"notebooks/data/rdi_{N_FIRST_SKIP}_{N_LAST_SKIP}",
    mast_folder = "notebooks/data/mast",
    reprocess = True
)