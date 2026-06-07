

from oakley import *
import os
import sys
from pathlib import Path
from .jwst_fits import JFits
from typing import Literal
from .decorators import check_imports, check_paths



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



@check_imports("astroquery", "jwst")
@check_paths("CRDS_PATH", "CRDS_SERVER_URL", "MIRIX_RDI", "MIRIX_MAST", check_existence=False)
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
    reprocess: bool = False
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
    """

    # 1. Check inputs
    from astroquery.mast import Observations
    if isinstance(pids, int):
        pids = [pids]
    if isinstance(filters, str):
        filters = [filters]
    if targets is not None and isinstance(targets, str):
        targets = [targets]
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

    if output_folder is None:
        output_folder = os.environ["MIRIX_RDI"]
    if mast_folder is None:
        mast_folder = os.environ["MIRIX_MAST"]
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
            filters=filters,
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

    download_infos = []
    with Message(f"Downloading {len(products)} files"):
        for i in ProgressBar(range(len(products)), size=len(products)):
            product = products[i]
            download = Observations.download_products(
                product,
                download_dir=mast_folder,
                mrp_only=False,
                cache=True
            )
            download_infos.append(download)
    
    filepaths = [
        download_info["Local Path"][0] for download_info in download_infos
    ]
    # keep only files that exist (sometimes the download fails without raising an error)
    filepaths = [filepath for filepath in filepaths if os.path.isfile(filepath)]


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
        
            # 2. Process UNCAL to RATE and RATEINTS
            with Task(f"Pipeline {cstr(_from):b} to {cstr(_to):b}..."):
                for in_filepath, out_filepath in ProgressBar(zip(filepaths, out_filepaths), size=len(filepaths)):
                    if not os.path.isfile(out_filepath) or reprocess:
                        from jwst.pipeline import Detector1Pipeline
                        # get the number of groups in the header
                        import copy
                        steps_local = copy.deepcopy(uncal2rate_steps)
                        if "lastgroup" in steps_local["ramp_fit"]:
                            if steps_local["ramp_fit"]["lastgroup"] is None:
                                del steps_local["ramp_fit"]["lastgroup"]
                            else:
                                if steps_local["ramp_fit"]["lastgroup"] < 0:
                                    steps_local["ramp_fit"]["lastgroup"] = JFits(in_filepath, memmap=True).ngroups + steps_local["ramp_fit"]["lastgroup"]
                   
                        Message(f"Steps for {os.path.basename(in_filepath)}:").list(steps_local)
                        Detector1Pipeline.call(
                            in_filepath,
                            save_results=True,
                            steps=steps_local,
                            output_dir=os.path.dirname(in_filepath)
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
            obs_IDs = [JFits.get_unique_observation_ID(filepath) for filepath in filepaths]
        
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
            jfits_combined = JFits.concatenate_segments(
                [JFits(filepath) for filepath in uid_filepaths],
                int_dim = None if _to in ["cal", "rate"] else 0
            )
            out_filepath = os.path.join(
                output_folder,
                jfits_combined.nice_filename()
            )
            # add the original folders of segments to the header
            jfits_combined.header["ORIGDIR"] = ",".join(set(os.path.dirname(filepath) for filepath in uid_filepaths))

            jfits_combined.save(out_filepath)
            combined_filepaths.append(out_filepath)

        
    return combined_filepaths

    
    






if __name__ == "__main__":

    @cli
    def jwst_download_cli(
        pids: str,
        filters: str,
        targets: str = "NONE",
        _from: Literal["uncal", "rate", "cal", "rateints", "calints"] = "rate",
        _to: Literal["uncal", "rate", "cal", "rateints", "calints"] = "cal",
        output_folder: str = "NONE",
        mast_folder: str = "NONE"
    ):
        """
        Downloads the relevant JWST files from MAST for given proposal ID(s), filter(s) and target(s). 
        The files are downloaded from a specified level of reduction, and further reduced to a specified
        level.

        Parameters
        ----------
        pids : str
            The proposal ID(s) for which to download the data, separated by commas if multiple.
            Will be converted to integers internally.
        filters : str
            The filter(s) for which to download the data, separated by commas if multiple.
        targets : str, optional
            The target(s) for which to download the data, separated by commas if multiple. Aliases are allowed and will be automatically checked.
            If "NONE", matches all targets. Defaults to "NONE".
        _from : str, optional
            The level of reduction from which to download the data. Must be one of "uncal", "rate", "cal", "rateints" or "calints". Defaults to "rate".
        _to : str, optional
            The level of reduction to which to further reduce the data after downloading. Must be one of "uncal", "rate", "cal", "rateints", "calints". Defaults to "cal".
        output_folder : str, optional
            The folder in which to save the observation files. If "NONE", defaults to `os.environ["MIRIX_RDI"]`. Defaults to "NONE".
        mast_folder : str, optional
            The folder in which to save the MAST query results. If "NONE", defaults to `os.environ["MIRIX_MAST"]`. Defaults to "NONE".

        Returns
        -------
        filepaths : list[str]
            The filepaths of the downloaded files.
        """
        
        # 1. Convert inputs
        pids = [int(pid.strip()) for pid in pids.split(",")]
        filters = [filt.strip() for filt in filters.split(",")]
        targets = [t.strip() for t in targets.split(",")] if targets != "NONE" else None
        output_folder = None if output_folder == "NONE" else output_folder
        mast_folder = None if mast_folder == "NONE" else mast_folder

        # 2. Call the download function
        filepaths = jwst_download(
            pids=pids,
            filters=filters,
            targets=targets,
            _from=_from,
            _to=_to,
            output_folder=output_folder,
            mast_folder=mast_folder
        )

        Message("Downloaded files:", "#").list(filepaths)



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
    reprocess: bool = False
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
    """

    # 1. Check inputs
    from astroquery.mast import Observations
    if isinstance(pids, int):
        pids = [pids]
    if isinstance(filters, str):
        filters = [filters]
    if targets is not None and isinstance(targets, str):
        targets = [targets]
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

    if output_folder is None:
        output_folder = os.environ["MIRIX_RDI"]
    if mast_folder is None:
        mast_folder = os.environ["MIRIX_MAST"]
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
            filters=filters,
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

    download_infos = []
    with Message(f"Downloading {len(products)} files"):
        for i in ProgressBar(range(len(products)), size=len(products)):
            product = products[i]
            download = Observations.download_products(
                product,
                download_dir=mast_folder,
                mrp_only=False,
                cache=True
            )
            download_infos.append(download)
    
    filepaths = [
        download_info["Local Path"][0] for download_info in download_infos
    ]
    # keep only files that exist (sometimes the download fails without raising an error)
    filepaths = [filepath for filepath in filepaths if os.path.isfile(filepath)]


    # -------------------------- #
    # !-- Process UNCAL2RATE --! #
    # -------------------------- #

    if _from == "uncal":
        if _to in ["rate", "cal", "rateints", "calints", "ramp"]:
            # 1. Guess the output file names
            # --- MODIFIÉ : Utilisation de os.path.basename et os.path.join pour forcer l'écriture dans pipeline_folder ---
            out_filepaths = [
                os.path.join(pipeline_folder, os.path.basename(filepath).replace("uncal.fits", "rateints.fits")) if "ints" in _to else (
                    os.path.join(pipeline_folder, os.path.basename(filepath).replace("uncal.fits", "rate.fits")) if _to != "ramp" else (
                    os.path.join(pipeline_folder, os.path.basename(filepath).replace("uncal.fits", "ramp.fits")) 
                ))
                for filepath in filepaths
            ]
        
            # 2. Process UNCAL to RATE and RATEINTS
            with Task(f"Pipeline {cstr(_from):b} to {cstr(_to):b}..."):
                for in_filepath, out_filepath in ProgressBar(zip(filepaths, out_filepaths), size=len(filepaths)):
                    if not os.path.isfile(out_filepath) or reprocess:
                        from jwst.pipeline import Detector1Pipeline
                        # get the number of groups in the header
                        import copy
                        steps_local = copy.deepcopy(uncal2rate_steps)
                        if "lastgroup" in steps_local["ramp_fit"]:
                            if steps_local["ramp_fit"]["lastgroup"] is None:
                                del steps_local["ramp_fit"]["lastgroup"]
                            else:
                                if steps_local["ramp_fit"]["lastgroup"] < 0:
                                    steps_local["ramp_fit"]["lastgroup"] = JFits(in_filepath, memmap=True).ngroups + steps_local["ramp_fit"]["lastgroup"]
                   
                        Message(f"Steps for {os.path.basename(in_filepath)}:").list(steps_local)
                        Detector1Pipeline.call(
                            in_filepath,
                            save_results=True,
                            steps=steps_local,
                            output_dir=pipeline_folder # --- MODIFIÉ : Remplacement de os.path.dirname(in_filepath) par pipeline_folder ---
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
        # --- MODIFIÉ : Utilisation de os.path.basename et os.path.join pour cibler pipeline_folder ---
        out_filepaths = [
            os.path.join(pipeline_folder, os.path.basename(filepath).replace(f"{_from}.fits", f"{_to}.fits")) for filepath in filepaths
        ]
        with Task(f"Pipeline {cstr(_from):b} to {cstr(_to):b}..."):
            for in_filepath, out_filepath in ProgressBar(zip(filepaths, out_filepaths), size=len(filepaths)):
                if not os.path.isfile(out_filepath) or reprocess:
                    from jwst.pipeline import Image2Pipeline
                    Image2Pipeline.call(
                        in_filepath,
                        save_results=True,
                        steps=rate2cal_steps,
                        output_dir=pipeline_folder # --- MODIFIÉ : Remplacement de os.path.dirname(in_filepath) par pipeline_folder ---
                    )
            filepaths = out_filepaths
        _from = _to
    

    # ------------------------ #
    # !-- Combine Segments --! #
    # ------------------------ #


    with Task("Combining segments..."):
        # 1. Get JFits unique observation IDs
        with Task("Reading observation IDs from file headers..."):
            obs_IDs = [JFits.get_unique_observation_ID(filepath) for filepath in filepaths]
        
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
            jfits_combined = JFits.concatenate_segments(
                [JFits(filepath) for filepath in uid_filepaths],
                int_dim = None if _to in ["cal", "rate"] else 0
            )
            out_filepath = os.path.join(
                output_folder,
                jfits_combined.nice_filename()
            )
            # add the original folders of segments to the header
            jfits_combined.header["ORIGDIR"] = ",".join(set(os.path.dirname(filepath) for filepath in uid_filepaths))

            jfits_combined.save(out_filepath)
            combined_filepaths.append(out_filepath)

        
    return combined_filepaths