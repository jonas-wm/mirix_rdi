

from oakley import *
import os
import sys
from pathlib import Path
from .jwst_fits import JFits
from typing import Literal
from .decorators import check_imports, check_paths
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
import copy
import time

# ------------- #
# !-- Steps --! #
# ------------- #


def get_steps_dict(filters:str|list[str]) -> dict:
    """
    Returns a default dictionnary containing the steps to go from UNCAL to CAL files.
    
    Maximum cores is set to `jump` and `ramp_fit` but my cause the code to crash if not safeguarded inside a `if __name__ == "__main__".`
    If this is an issue, set to None.
    """
    filters = [filters] if isinstance(filters, str) else filters
    # check that all are corono or none corono
    assert all(filter.upper() in ["F1065C", "F1140C", "F1550C"] for filter in filters) or all(filter.upper() not in ["F1065C", "F1140C", "F1550C"] for filter in filters), "All filters must be either coronagraphic or non-coronagraphic."
    skip_flat = any(filter.upper() in ["F1065C", "F1140C", "F1550C"] for filter in filters)
    # never use the flat for coronagraphic observations

    steps = {
        # 1. UNCAL to RATE
        'group_scale': {"skip": True},
        'dq_init': {"skip": False},
        'emicorr': {"skip": False},
        'saturation': {"skip": False},
        'ipc': {"skip": True},
        'superbias': {"skip": False},
        'refpix': {"skip": True},
        'rscd': {"skip": False},
        'firstframe': {"skip": False},
        'lastframe': {"skip": False},
        'linearity': {"skip": False},
        'dark_current': {"skip": False},
        'reset': {"skip": False},
        'persistence': {"skip": False},
        'charge_migration': {"skip": True},
        'jump': {
            "skip": False,
        },
        'clean_flicker_noise': {"skip": True},
        'ramp_fit': {
            "skip": False,
            "firstgroup": 6,
            "lastgroup":None, # it supports negative values! (because my code handles it)
            "satfrac": None # automatically override "lastgroup" to aim for a given saturation fraction => allows matching BFE
        },
        'gain_scale': {"skip": True},
        # 2. RATE to CAL
        'bkg_subtract': {"skip": True},
        'flat_field': {"skip": skip_flat},
        'photom': {"skip": False},
        'resample': {"skip": True},

    }
    
    for key, step_dict in steps.items():
        step_dict["search_output_file"] = False
    return steps


# --------------- #
# !-- Workers --! #
# --------------- #

def _process_detector1_file(args):
    # 1. Gather the input arguemnts
    in_filepath, out_filepath, reprocess, uncal2rate_steps, satfrac_dict = args

    # 2. Check if the output file already exists
    if os.path.isfile(out_filepath) and not reprocess:
        return

    # 3. Load what is needed
    from jwst.pipeline import Detector1Pipeline
    steps_local = copy.deepcopy(uncal2rate_steps)
    jf = JFits(in_filepath, memmap=True) # data not loaded here

    # 4. Override lastgroup if satfrac is specified
    if satfrac_dict is not None:
        # > a. Get the saturation fraction for this file using the UID
        uid = jf.unique_observation_id
        satfrac = None
        target_satfrac = satfrac_dict["Target Saturation Fraction"]
        for i, uid_ in enumerate(satfrac_dict["UID"]):
            if uid_ == uid:
                satfrac = satfrac_dict["Saturation fraction"][i]
                new_ngroups = satfrac_dict["New number of groups"][i]
                break
        if new_ngroups is not None:
            steps_local["ramp_fit"]["lastgroup"] = new_ngroups

    if "lastgroup" in steps_local["ramp_fit"]:
        if steps_local["ramp_fit"]["lastgroup"] is None:
            del steps_local["ramp_fit"]["lastgroup"]
        elif steps_local["ramp_fit"]["lastgroup"] < 0:
            steps_local["ramp_fit"]["lastgroup"] = (
                JFits(in_filepath, memmap=True).ngroups
                + steps_local["ramp_fit"]["lastgroup"]
            )

            if steps_local["ramp_fit"]["lastgroup"] < 1:
                steps_local["ramp_fit"]["lastgroup"] = 1

    if (
        "firstgroup" in steps_local["ramp_fit"] and "lastgroup" in steps_local["ramp_fit"]
        and steps_local["ramp_fit"]["lastgroup"] < steps_local["ramp_fit"]["firstgroup"]
    ):
        steps_local["ramp_fit"]["lastgroup"] = steps_local["ramp_fit"]["firstgroup"]

    Detector1Pipeline.call(
        in_filepath,
        save_results=True,
        steps=steps_local,
        output_dir=os.path.dirname(in_filepath),
    )





@check_imports("astroquery", "jwst")
@check_paths("CRDS_PATH", "CRDS_SERVER_URL", check_existence=False)
def jwst_download(
    pids: int|list[int],
    filters: str|list[str],
    targets: str|list[str] = None,
    _from: Literal["uncal", "rate", "cal", "rateints", "calints"] = "rate",
    _to: Literal["uncal", "rate", "cal", "rateints", "calints"] = "cal",
    output_folder: str = None,
    mast_folder: str = None,
    pipeline_folder: str = None,
    steps: dict = None,
    reprocess: bool = False,
    query_filters: str|list[str] = None,
    n_threads: int = 8,
    n_cpus: int = 1
) -> list[str]:
    """
    Downloads the relevant JWST files from MAST for given proposal ID(s), filter(s) and target(s). 
    The files are downloaded from a specified level of reduction, and further reduced to a specified
    level.

    Parameters
    ----------
    pids : int | list[int]
        The proposal ID(s) for which to download the data.
    filters : str | list[str]
        The filter(s) for which to download the data.
    targets : str | list[str], optional
        The target(s) for which to download the data. Aliases are allowed and will be automatically checked.
    _from : str, optional
        The level of reduction from which to download the data. Must be one of "uncal", "rate", "cal", "rateints" or "calints". Defaults to "rate".
    _to : str, optional
        The level of reduction to which to further reduce the data after downloading. Must be one of "uncal", "rate", "cal", "rateints", "calints". Defaults to "cal".
    output_folder : str, optional
        The folder in which to save the observation files. Defaults to `os.environ["MIRIX_RDI"]`.
    mast_folder : str, optional
        The folder in which to save the MAST query results. Defaults to `os.environ["MIRIX_MAST"]`.
    pipeline_folder: str, optional
        The folder in which to save the intermediate pipeline products. If None, saves in `mast_folder`. Defaults to None.
    steps: dict, optional
        A dictionary specifying which steps to skip or keep, alonside some parameters, for the steps
        of the data reduction pipeline. If None, uses the default steps specified in `get_steps_dict()`. Defaults to None.
    reprocess: bool, optional
        Whether to reprocess the data even if the output files already exist.
        Defaults to False.
    query_filters: str| list[str], optional
        Some filters are not available by query. You sometimes need to query for a different filter, and then
        filter the results to the desired filter. This parameter allows you to specify the filter(s) that will
        be used for the MAST query, while the `filters` parameter will be used to filter the results. Defaults to None.
        Use when you want the FND filters (target acquisition for coronagraphy). For instance, `filters` = "FND"`, `query_filters` = "F1140C".
    n_threads: int, optional
        The number of threads to use for downloading the data. Defaults to 8. Don't put too much because at some point
        MAST will start to complain and throttle.
    n_cpus: int, optional
        The number of CPUs to use for processing the data. Defaults to 1.
    """

    # 1. Check inputs
    from astroquery.mast import Observations
    if isinstance(pids, int):
        pids = [pids]
    if isinstance(filters, str):
        filters = [filters]
    if targets is not None and isinstance(targets, str):
        targets = [targets]
    if query_filters is None:
        query_filters = filters
    if isinstance(query_filters, str):
        query_filters = [query_filters]

    steps = get_steps_dict(filters) if steps is None else steps
    uncal2rate_steps = {key: value for key, value in steps.items() if key not in ["bkg_subtract", "flat_field", "photom", "resample"]}
    rate2cal_steps = {key: value for key, value in steps.items() if key in ["bkg_subtract", "flat_field", "photom", "resample"]}

    # 2. Check that the combination of _from and _to is valid
    assert _from in ["uncal", "rate", "cal", "rateints", "calints", "ramp"], "_from must be one of 'uncal', 'rate', 'cal', 'rateints' or 'calints'."
    assert _to in ["uncal", "rate", "cal", "rateints", "calints", "ramp"], "_to must be one of 'uncal', 'rate', 'cal', 'rateints', 'calints', 'ramp'."
    
    _from = _from.lower()
    _to = _to.lower()

    orders = [
        ["uncal", "ramp"],
        ["uncal", "rate", "cal"],
        ["uncal", "rateints", "calints"]
    ]

    assert any(
        _from in order and _to in order and order.index(_from) <= order.index(_to)
        for order in orders
    ), f"Invalid combination of _from and _to. Must be one of: {' | '.join(' --> '.join(order) for order in orders)}."

    # ---------------------- #
    # !-- Create Folders --! #
    # ---------------------- #

    mirix_folder = os.environ.get("MIRIX", os.path.expanduser("~/.mirix"))
    if output_folder is None:
        output_folder = os.environ.get("MIRIX_RDI", os.path.join(mirix_folder, "rdi_data"))
    if mast_folder is None:
        mast_folder = os.environ.get("MIRIX_MAST", os.path.join(mirix_folder, "mast_data"))
    if pipeline_folder is None:
        pipeline_folder = mast_folder
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(mast_folder, exist_ok=True)
    os.makedirs(pipeline_folder, exist_ok=True)


    # ----------------- #
    # !-- Find Data --! #
    # ----------------- #

    with Task("Querying MAST for relevant files..."):
        obs = Observations.query_criteria(
            obs_collection="JWST",
            proposal_id=pids,
            #filters=filters,
            filters=query_filters
        )

        Message(f"Found {len(obs)} files.", "#")
    
    # filter out target names
    if targets is not None:
        target_names = list(set(obs["target_name"]))
        with Task("Identifying matching target names..."):
            from oplanet import is_star_alias
            target_names = [
                t for t in target_names if any(
                    is_star_alias(target, t) for target in targets
                )
            ]
            Message(f"Identifed targets").list(target_names)
    
    # filter out target names
    if targets is not None:
        obs = obs[[target_name in target_names for target_name in obs["target_name"]]]
        Message(f"Found {len(obs)} files matching targets.", "#")
    

    # --------------------- #
    # !-- Download data --! #
    # --------------------- #

    products = Observations.get_product_list(obs)
    #products.to_pandas().to_csv("all_products.csv", index=False)
    # filter out the products that correspond to the wrong filter
    products = products[
        [product["filters"].split(";")[0] in filters for product in products]
    ]
    Message(f"Found {len(products)} products matching filters.", "#")

    products = Observations.filter_products(
        products,
        productType="SCIENCE",
        productSubGroupDescription=_from.upper(),
    )
    #products.to_pandas().to_csv("filtered_products.csv", index=False)
    download_infos = []
    with Message(f"Downloading {len(products)} files"):
        #for i in ProgressBar(range(len(products)), size=len(products)):
        #    product = products[i]
        #    download = Observations.download_products(
        #        product,
        #        download_dir=mast_folder,
        #        mrp_only=False,
        #        cache=True
        #    )
        #    download_infos.append(download)
        def download_product(product):
            try:
                result = Observations.download_products(
                    product,
                    download_dir=mast_folder,
                    mrp_only=False,
                    cache=True
                )
                return result
            except Exception as e:
                Message(f"Error downloading product {product['obs_id']}:", "!").print(e)
                return None

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            download_infos = list(
                ProgressBar(executor.map(download_product, products), size=len(products))
            )
            # remove None
    download_infos = [download_info for download_info in download_infos if download_info is not None]

    
    filepaths = [
        download_info["Local Path"][0] for download_info in download_infos
    ]
    # keep only files that exist (sometimes the download fails without raising an error)
    filepaths = [filepath for filepath in filepaths if os.path.isfile(filepath)]
    # remove duplicates (don't ask me how this can happen, but it does)
    filepaths = list(dict.fromkeys(filepaths))


    # -------------------------- #
    # !-- Process UNCAL2RATE --! #
    # -------------------------- #

    if _from == "uncal":
        if _to in ["rate", "cal", "rateints", "calints", "ramp"]:
            # 1. Guess the output file names
            out_filepaths = [
                filepath.replace("uncal.fits", "rateints.fits") if "ints" in _to else (
                    filepath.replace("uncal.fits", "rate.fits") if _to != "ramp" else (
                    filepath.replace("uncal.fits", "ramp.fits") 
                ))
                for filepath in filepaths
            ]

            # 2. Collect Vizier photometry for targets if needed
            if (target_satfrac := steps["ramp_fit"].get("satfrac", None)) is not None:
                # Find all targets in the filepaths
                with Task("Precomputing saturation fractions for targets..."):
                    satfrac_dict = {
                        "UID": [],
                        "Target": [],
                        "Saturation fraction": [],
                        "Number of groups": [],
                        "Integration time (s)": [],
                        "New number of groups": [],
                        "Target Saturation Fraction": []
                    }
                    for filepath in ProgressBar(filepaths):
                        jf = JFits(filepath, memmap=True)
                        try:
                            satfrac = jf.get_saturation_fraction()
                            satfrac_dict["UID"].append(jf.unique_observation_id)
                            satfrac_dict["Target"].append(jf.target)
                            satfrac_dict["Saturation fraction"].append(satfrac)
                            satfrac_dict["Number of groups"].append(jf.ngroups)
                            satfrac_dict["Integration time (s)"].append(jf.integration_time_s)
                            satfrac_dict["Target Saturation Fraction"].append(target_satfrac)
                            satfrac_dict["New number of groups"].append(jf.ngroups if satfrac is None else min(int(round(jf.ngroups * target_satfrac / satfrac)), jf.ngroups))
                        except Exception as e:
                            Message(f"Error computing saturation fraction for {jf.unique_observation_id} ({jf.target}):", "!").print(e)
                            satfrac_dict["UID"].append(jf.unique_observation_id + " (error)")
                            satfrac_dict["Target"].append(jf.target)
                            satfrac_dict["Saturation fraction"].append(None)
                            satfrac_dict["Number of groups"].append(jf.ngroups)
                            satfrac_dict["Integration time (s)"].append(jf.integration_time_s)
                            satfrac_dict["Target Saturation Fraction"].append(target_satfrac)
                            satfrac_dict["New number of groups"].append(None)
                       
                    Message("Saturation fractions:").table(satfrac_dict)
                    time.sleep(5) # wait a bit to let the user read the table
            else:
                satfrac_dict = None

            if "satfrac" in steps["ramp_fit"]:
                del steps["ramp_fit"]["satfrac"]
                

        
            # 3. Process UNCAL to RATE and RATEINTS
            with Task(f"Pipeline {cstr(_from):b} to {cstr(_to):b}..."):
                #for in_filepath, out_filepath in ProgressBar(zip(filepaths, out_filepaths), size=len(filepaths)):
                #    if not os.path.isfile(out_filepath) or reprocess:
                #        from jwst.pipeline import Detector1Pipeline
                #        # get the number of groups in the header
                #        import copy
                #        steps_local = copy.deepcopy(uncal2rate_steps)
                #        if "lastgroup" in steps_local["ramp_fit"]:
                #            if steps_local["ramp_fit"]["lastgroup"] is None:
                #                del steps_local["ramp_fit"]["lastgroup"]
                #            else:
                #                if steps_local["ramp_fit"]["lastgroup"] < 0:
                #                    steps_local["ramp_fit"]["lastgroup"] = JFits(in_filepath, memmap=True).ngroups + steps_local["ramp_fit"]["lastgroup"]
                #                    if steps_local["ramp_fit"]["lastgroup"] < 0:
                #                        steps_local["ramp_fit"]["lastgroup"] = 0
                #        # make last group at last equal to first group
                #        if "firstgroup" in steps_local["ramp_fit"] and "lastgroup" in steps_local["ramp_fit"]:
                #            if steps_local["ramp_fit"]["lastgroup"] < steps_local["ramp_fit"]["firstgroup"]:
                #                steps_local["ramp_fit"]["lastgroup"] = steps_local["ramp_fit"]["firstgroup"]
                #        
                #   
                #        Message(f"Steps for {os.path.basename(in_filepath)}:").list(steps_local)
                #        Detector1Pipeline.call(
                #            in_filepath,
                #            save_results=True,
                #            steps=steps_local,
                #            output_dir=os.path.dirname(in_filepath)
                #        )
                #filepaths = out_filepaths
                tasks = [
                    (in_filepath, out_filepath, reprocess, uncal2rate_steps, satfrac_dict)
                    for in_filepath, out_filepath in zip(filepaths, out_filepaths)
                ]

                with ProcessPoolExecutor(max_workers=n_cpus) as executor:
                    list(
                        ProgressBar(
                            executor.map(_process_detector1_file, tasks),
                            size=len(tasks),
                        )
                    )

                filepaths = out_filepaths

            if "ints" in _to:
                _from = "rateints"
            else:
                if _to == "ramp":
                    _from = "ramp"
                else:
                    _from = "rate"
    

    # ------------------------ #
    # !-- Process RATE2CAL --! #
    # ------------------------ #

    if (_from == "rate" and _to == "cal") or (_from == "rateints" and _to == "calints"):
        # 1. Guess the output file names
        out_filepaths = [
            filepath.replace(f"{_from}.fits", f"{_to}.fits") for filepath in filepaths
        ]
        with Task(f"Pipeline {cstr(_from):b} to {cstr(_to):b}..."):
            for in_filepath, out_filepath in ProgressBar(zip(filepaths, out_filepaths), size=len(filepaths)):
                if not os.path.isfile(out_filepath) or reprocess:
                    from jwst.pipeline import Image2Pipeline
                    Image2Pipeline.call(
                        in_filepath,
                        save_results=True,
                        steps=rate2cal_steps,
                        output_dir=os.path.dirname(in_filepath)
                    )
            filepaths = out_filepaths
        _from = _to
    

    # ------------------------ #
    # !-- Combine Segments --! #
    # ------------------------ #


    with Task("Combining segments..."):
        # 1. Get JFits unique observation IDs
        with Task("Reading observation IDs from file headers..."):
            obs_IDs = [JFits(filepath, memmap=True).unique_observation_id for filepath in filepaths]
        
        # 2. Group filepaths by observation ID
        obs_ids_2_filepaths = {}
        for obs_ID, filepath in zip(obs_IDs, filepaths):
            if obs_ID not in obs_ids_2_filepaths:
                obs_ids_2_filepaths[obs_ID] = []
            obs_ids_2_filepaths[obs_ID].append(filepath)
        
        # 3. For each observation ID, sort by segment number
        with Task("Sorting segments..."):
            obs_ids_2_filepaths = {
                obs_ID: sorted(filepaths, key=JFits.get_segment_number)
                for obs_ID, filepaths in obs_ids_2_filepaths.items()
            }
    
        # 4. Combine the segments for each observation ID
        combined_filepaths = []
        for obs_ID, uid_filepaths in ProgressBar(obs_ids_2_filepaths.items(), size=len(obs_ids_2_filepaths)):
            Message("Combining segments:").list(uid_filepaths)
            Message("Corresponding uids:").list([JFits(filepath, memmap=True).unique_observation_id for filepath in uid_filepaths])
            jfits_combined = JFits.concatenate_segments(
                [JFits(filepath) for filepath in uid_filepaths],
                int_dim = None if _to in ["cal", "rate"] else 0
            )
            out_filepath = os.path.join(
                output_folder,
                jfits_combined.nice_filename()
            )
            Message(f"Saving combined file to {out_filepath}...")
            # add the original folders of segments to the header
            jfits_combined.header["ORIGDIR"] = ",".join(set(os.path.dirname(filepath) for filepath in uid_filepaths))

            jfits_combined.save(out_filepath)
            combined_filepaths.append(out_filepath)

        
    return combined_filepaths
