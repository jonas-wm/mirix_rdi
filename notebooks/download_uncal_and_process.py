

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

# jw03730010001_03101_00001-seg004_mirimage_uncal.fits

if __name__ == "__main__":

    N_FIRST_SKIP = 6
    N_LAST_SKIP = -10 # LHS and TOI have 36 and 31 respectively # 16 is more or less were BFE starts => we have cut the exposure time in 3

    steps = get_steps_dict(filters="F1500W")

    steps["ramp_fit"]["firstgroup"] = N_FIRST_SKIP
    steps["ramp_fit"]["lastgroup"] = N_LAST_SKIP


    jwst_download(
        pids = 3730,
        filters = "F1500W",
        targets = ["LHS 1140", "TOI 1468"],
        _from = "uncal",
        _to = "cal",
        steps = steps,
        output_folder = f"notebooks/data/rdi_{N_FIRST_SKIP}_{N_LAST_SKIP}",
        mast_folder = "notebooks/data/mast",
        pipeline_folder = "notebooks/data/pipeline_uncal2cal",
        reprocess = True
    )