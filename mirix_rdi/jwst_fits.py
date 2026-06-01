

import os
from oakley import *
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import SkyCoord
import copy
import numpy as np
import datetime
from .decorators import check_imports
from typing import Literal

import oplanet


class JFits:
    """
    A class to open JWST fits files, load and save file, and extract data easily and propagate uncertainties
    efficiently.

    Can handle UNCAL, RATE, RATEINT, CAL and CALINTS files.

    Intended to be used with MIRI, if used with other innstruments, some methods and properties
    might not work.
    """

    def __init__(self, filepath:str):
        """
        Loads a JWST fits file and initializes the JFits object.

        Parameters
        ----------
        filepath: str
            The path to the fits file. Must end with `_uncal.fits`, `_rate.fits`, `_rateints.fits`, `_cal.fits` or `_calints.fits`.
            Expected to be outputs of the JWST pipeline.
        """
        assert os.path.isfile(filepath), f"File {filepath} does not exist."
        self._filepath = filepath
        self.hdul = fits.open(filepath, memmap=False)

    def copy(self) -> 'JFits':
        """
        Creates a shallow copy of the JFits object, with a deepcopy
        of the HDUList.
        """
        new_obj = copy.copy(self) # shallow copy
        new_obj.hdul = copy.deepcopy(self.hdul) # deep copy of the hdul
        return new_obj
    
    def _get_data(self, ext:str) -> np.ndarray:
        """
        Loads the data from the specified extension. If the extension is not present, returns an array of NaNs
        with the same shape as the data in the primary extension.
        """
        if ext not in self.hdul:
            return np.full_like(self.data, np.nan)
        return self.hdul[ext].data
    
    def apply(self, func, data_exts:list[str]) -> None:
        """
        In place modification of the data present in the specified extensions, by applying
        a given function to them.

        Parameters
        ----------
        func: function
            The function to apply to the data. Must take a numpy array as input and return a numpy array of the same shape.
        data_exts: list of str
            The extensions to which the function should be applied. By default, it applies to the main data and the error and variance extensions.
        """
        for ext in data_exts:
            if ext in self.hdul:
                try:
                    new_data = func(self.hdul[ext].data)
                    assert new_data.shape == self.hdul[ext].data.shape, f"Function output shape {new_data.shape} does not match original data shape {self.hdul[ext].data.shape} for extension {ext}."
                    self.hdul[ext].data = new_data
                except Exception as e:
                    Message(f"Error applying function to extension {cstr(ext):r}: {cstr(e):r}", "!")
            else:
                Message(f"Extension {cstr(ext):r} not found in the fits file, skipping.", "!")
    

    # --------------- #
    # !-- Display --! #
    # --------------- #

    def display_header(self) -> None:
        """
        Nicely displays all the headers of the different extensions of the fits file.
        """
        # 0. Initialize container
        headers = {} # ext_name: {header_key: header_string}
        # 1. Iterate over all extensions, and print the header of each extension
        for ext in self.hdul:
            _header = ext.header
            _header_dict = {}
            # 2. Add each card to the header dict
            for card in _header.cards:
                key, value, comment = card
                if key.strip() == "":
                    continue # skip empty keys (like the END card)
                # 3. Format header + comment into a string
                if comment:
                    comment = cstr(f" # {comment}").green()
                else:
                    comment = ""
                header_string = f"{value}{comment}"
                _header_dict[key] = header_string
            headers[ext.name] = _header_dict

        # 4. Display the headers
        with Message(f"Header[{cstr(self.target):r}|{self.observation_number}|{self.observation_date}]", "!"):
            for ext_name, header_dict in headers.items():
                data = self.hdul[ext_name].data
                if data is not None:
                    shape_str = str(data.shape)
                else:
                    shape_str = "(/)"
                Message(f"Extension: {cstr(ext_name).red().bold()} {shape_str}", "?").list(header_dict)

    def display_steps(self) -> None:
        """
        Displays the steps applied to the data by the JWST pipeline, in green for
        steps that were applied, in red for steps that were skipped.

        See method `steps()` to get a dictionnary with steps and a boolean indicating if they were applied or not.
        """
        Message(f"Pipeline[{cstr(self.target):g}|{self.observation_number}|{self.observation_date}]", "#").todo(self.steps())

    def display(self) -> None:
        """
        Display the essential information about the fits file. For more details,
        see `display_header()` and `display_steps()`.
        """
        Message(f"JFits[{cstr(self.target):c}|{self.observation_number}|{self.observation_date}]", "i").list({
            # 1. Main info
            "Target": f"{self.target} ({self._target})",
            "Filter": self.filter,
            "Exposure Time (s)": self.exposure_time_s,
            "Proposal ID": self.pid,
            # 2. Info about the obs
            "Observation Number": self.observation_number,
            "Observation Date": self.observation_date,
            # 3. Info about the settings
            "Subarray": self.subarray,
            "Readout Pattern": self.readout_pattern,
            "Number of Integrations": self.nints,
            "Number of Groups": self.ngroups,
            # 4. Segment stuff
            "Segment Count": self.n_segments,
            "Segment Int. Range": self.integration_range,
            "Segment Int. Count": self.integration_count,
            "Segment Index": self.segment_index,
            # 5. Dither info
            "Dither Pattern": self.dither_pattern,
            "Dither Index": self.dither_i,
            "Dither Count": self.dither_n,
            # 6. Unit
            "Unit": self.unit,
            # 7. IO
            "Unique ID": self.unique_observation_id.rsplit("d", 1)[0],
            "Filename": os.path.basename(self._filepath),
            "Nice Filename": self.nice_filename()
        })

    # ------------ #
    # !-- Data --! #
    # ------------ #
    
    @property
    def data(self) -> np.ndarray:
        """Return the data of the first extension."""
        return self.hdul['SCI'].data
    
    @data.setter
    def data(self, new_data:np.ndarray) -> None:
        assert new_data.shape == self.data.shape, f"New data shape {new_data.shape} does not match original data shape {self.data.shape}."
        self.hdul['SCI'].data = new_data
    
    @property
    def shape(self) -> tuple[int]:
        return self.data.shape

    @property 
    def ndim(self) -> int:
        return self.data.ndim
    
    @property
    def error(self) -> np.ndarray:
        """
        Returns, if it exists, the error array of the data, built by the JWST data reduction pipeline.
        This extension is only available for CAL and CALINTS files.
        """
        return self._get_data('ERR')
    

    # -------------- #
    # !-- Errors --! #
    # -------------- #

    @property
    def var_read(self) -> np.ndarray:
        """
        Returns, if it exists, the read noise variance array of the data, built by the JWST data reduction pipeline.
        This extension is only available for CAL and CALINTS files.
        """
        return self._get_data('VAR_RNOISE')
    
    @property
    def var_poisson(self) -> np.ndarray:
        """
        Returns, if it exists, the variance due to the photon noise (which follows
        a poisson distribution) of the data. This extension is only available for CAL and CALINTS files.
        """
        return self._get_data('VAR_POISSON')
    
    @property
    def var_flat(self) -> np.ndarray:
        """
        Returns, if it exists, the variance due to the flat fielding of the data. This extension is only available for CAL and CALINTS files.
        """
        return self._get_data('VAR_FLAT')

    @property
    def noise(self) -> np.ndarray: return self.error # OMG thats ugly python
    
    @property
    def photon_noise(self) -> np.ndarray: return self.var_poisson

    @property
    def read_noise(self) -> np.ndarray: return self.var_read

    @property
    def flat_noise(self) -> np.ndarray: return self.var_flat


    # -------------- #
    # !-- Header --! #
    # -------------- #

    @property
    def header(self) -> str:
        """Return the primary header of the FITS file."""
        return self.hdul[0].header
    
    @property
    def type(self) -> str:
        """
        Returns the type of the fits file (uncal, rate, rateints, cal or calints), based on the filename.
        """
        return self._filepath.split("_")[-1].split(".")[0].lower()
    
    @property
    def detector(self) -> str:
        """
        Returns the name of the detector used for the observation.
        """
        return self.hdul[0].header['DETECTOR'].strip()
    
    @property
    def observation_number(self) -> int:
        """
        Return the observation number from the FITS header.
        """
        return int(self.hdul[0].header['OBSERVTN'])
    
    @property
    def target(self) -> str:
        """
        Return the target name from the FITS header. This is the name in the proposal.
        This might not be compatible with the name of the target in the SIMBAD database. If
        you need one, use the `_target` property.
        """
        return self.hdul[0].header['TARGPROP']
    
    @property
    def _target(self) -> str:
        """
        Return a catalog comaptible name for the target. Using the `target` attribute returns how the porposer names the star.
        """
        return self.hdul[0].header['TARGNAME']

    @property
    def wcs(self):
        """Return the WCS object from the first extension."""
        from astropy.wcs import WCS
        return WCS(self.hdul[1].header)
    
    @property
    def observation_date(self) -> str:
        """
        Returns the observation date in 'YYYY-MM-DD' format.
        """
        return self.hdul[0].header['DATE-OBS']
    
    @property
    def day_of_year(self) -> int:
        """
        Returns the day of the year for the observation date.
        """
        date_obj = datetime.datetime.strptime(self.observation_date, "%Y-%m-%d")
        return date_obj.timetuple().tm_yday
    
    @property
    def ngroups(self) -> int:
        """
        Returns the number of groups per integration.
        """
        return int(self.hdul[0].header['NGROUPS'])
    
    @property
    def nints(self) -> int:
        """
        Returns the number of integrations in the observation (or maybe a single exposure?)
        """
        return int(self.hdul[0].header['NINTS'])
    
    @property
    def subarray(self) -> str:
        """
        Returns the subarray name in lowercase (match `pandeia` convention).
        """
        return self.hdul[0].header['SUBARRAY'].lower().strip()
    
    @property
    def exposure_time_s(self) -> int:
        """
        Returns the effective exposure time in seconds, rounded to the nearest integer.
        This is the total exposure time of the whole observation. However, a single JWST
        data file may only contain a small portion (aka segment) of the whole observation.
        For the exposure time of the current segment only, use the `segment_exposure_time_s` property.
        """
        return int(round(float(self.hdul[0].header['EFFEXPTM'])))
    
    @property
    def integration_time_s(self) -> float:
        """
        Returns the duration of 1 integration in seconds, rounded to the 2nd decimal.
        """
        return round(float(self.hdul[0].header['EFFINTTM']), 2)
    
    @property
    def segment_exposure_time_s(self) -> int:
        """
        Returns the exposure time for the current segment in seconds, rounded to the nearest integer.
        """
        return int(round(self.exposure_time_s * self.integration_count / self.nints))
    
    @property
    def pid(self) -> int:
        """
        Returns the proposal ID.
        """
        return int(self.hdul[0].header['PROGRAM'].strip())
    
    @property
    def filter(self) -> str:
        """
        Returns the filter name used in the observation.
        """
        return self.hdul[0].header['FILTER'].strip()
    
    @property
    def readout_pattern(self) -> str:
        """
        Returns the readout pattern used in the observation.
        """
        return self.hdul[0].header['READPATT'].strip()
    
    @property
    def dither_pattern(self) -> str:
        return self.hdul[0].header.get('PATTTYPE', 'NONE').strip()
    
    @property
    def dither(self) -> bool:
        return self.dither_pattern != 'NONE'
    
    @property
    def dither_i(self) -> int:
        """
        Returns the dither position index (0-based). This returns 0 if no dithering.
        """
        return self.hdul[0].header.get('PATT_NUM', 1) - 1
    
    @property
    def dither_n(self) -> int:
        """
        Returns the total number of dither positions. This returns 1 if no dithering.
        """
        return self.hdul[0].header.get('NUMDTHPT', 1)
    
    @property
    def dither_arcsec(self) -> np.ndarray:
        """
        Returns the dither position offsets in arcseconds (X, Y). Returns 0,0 if no dithering.
        Returns the position in arcsec, relative to the center of the image.
        """
        if not self.dither:
            return np.array((0.0, 0.0))
        return np.array((self.header["XOFFSET"], self.header["YOFFSET"]))
    
    @property
    def target_position(self) -> np.ndarray:
        """
        Expected coordinates of the target in pixels (X, Y) in the image (so relative to
        bottom left corner). In pixels.
        """
        ra = self.header["TARG_RA"]
        dec = self.header["TARG_DEC"]

        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
        wcs = self.wcs
        x, y = wcs.world_to_pixel(coord)
        return np.array((x, y))
    
    @property
    def image_center(self) -> np.ndarray:
        """
        Returns x, y the coordinates of the center of the image. In pixels.
        """
        x_center, y_center = (np.array(self.data.shape) - 1) / 2
        return np.array((x_center, y_center))
    
    @property
    def target_offset(self) -> np.ndarray:
        """
        Returns the offset of the target from the center of the image. In arcseconds.
        To match the convention of the dither offsets.
        """
        # 1. Get the target position in pixels
        target_pos = self.target_position
        # 2. Get the center of the image in pixels
        center = self.image_center
        # 3. Return the offset in arcseconds
        return (target_pos - center) * 0.11
    
    @property
    def unit(self) -> str:
        """
        Return the unit of the data in the first extension. Should be MJy/sr, unless converted.
        """
        return self.hdul[1].header['BUNIT'].strip()
    
    @property
    def n_segments(self) -> int:
        """
        Returns the total number of segments for this observation.
        """
        return self.hdul[0].header.get('EXSEGTOT', 1)
    
    @property
    def segment_index(self) -> int:
        """
        Returns the index of this segment (0-based) in all segments.
        """
        return self.hdul[0].header.get('EXSEGNUM', 1) - 1
    
    @property
    def integration_range(self) -> tuple[int]:
        """
        Returns the range of integrations (start, end) for this segment.
        """
        start = self.hdul[0].header.get('INTSTART', 1)
        end = self.hdul[0].header.get('INTEND', self.nints)
        return (start, end)
    
    @property
    def integration_count(self) -> int:
        """
        Returns the number of integrations in this segment.
        """
        start, end = self.integration_range
        return end - start + 1
    

    # ---------- #
    # !-- ID --! #
    # ---------- #

    @property
    def unique_observation_id(self) -> str:
        """
        Unique observation ID (the one form the fits file, but with the dither index and observation number
        to make it truely unique for each segment of each observation).

        To get the unique ID from the fits files, use `jfits.unique_observation_id.rsplit('d', 1)[0]`.
        """
        return self.hdul[0].header['OBS_ID'].strip() + "d" + (str(self.dither_i) if self.dither else '0') + "o" + str(self.observation_number)
    
    


    # ------------ #
    # !-- Meta --! #
    # ------------ #

    @check_imports("jwst")
    def steps(self) -> dict:
        """
        Loads the fit file with the `jwst` package and returns a dictionnary
        with keys being the names of the steps of the JWST pipeline, and values
        being wether they were applied or not.
        """
        from jwst import datamodels
        dm = datamodels.open(self._filepath)
        meta_steps = dict(dm.meta.cal_step.items())
        meta_steps = {k: v.lower()=="complete" for k, v in meta_steps.items()}
        return meta_steps
    


    # ------------------- #
    # !-- Propcessing --! #
    # ------------------- #

    def toJy(self) -> None:
        """
        Converts the data from MJy/sr to Jy/pixel, in place.
        """
        if self.unit.lower() =="jy.pixel":
            return # alreay in jy per pixel
        assert "mjy" in self.unit.lower(), f"Data is not in 'MJy/sr', cannot convert to Jy/pixel. Current unit: {self.unit}"

        from .conversion_utils import convert_Mjysr_to_jypxl
        self.apply(convert_Mjysr_to_jypxl, data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT'])
        self.apply(convert_Mjysr_to_jypxl, data_exts=['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']) # all are var -> need to apply a second time
        self.hdul[1].header['BUNIT'] = 'Jy/pixel'
    
    @check_imports("jwst")
    def remove_flagged_pixels(
        self,
        flags: list[str] = ["DO_NOT_USE", "SATURATED", "DEAD", "HOT"]
    ):
        """
        Sets pixels flagged by the JWST pipeline to NaNs.
        """
        from jwst.datamodels import dqflags
        bad_flags = np.bitwise_or.reduce([dqflags.pixel[flag_name] for flag_name in flags])
        bad_pixels_mask = (self.data_quality & bad_flags) != 0
        self.apply(
            lambda data: np.where(bad_pixels_mask, np.nan, data),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )

    def fill_nans(self):
        """Fill NaN values in the data and everything else as well"""
        from .fft_utils import fill_nans_image
        self.apply(
            fill_nans_image,
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )
    
    def remove_bad_pixels(self):
        """
        Locate bad pixels in the data. Sets to NaN across all data
        extensions. Run `fill_nans()` next to fill the NaNs.
        """
        bad_pixels_mask = np.isnan(self.data)
        self.apply(
            lambda data: np.where(bad_pixels_mask, np.nan, data),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )

    def crop_to(self, shape:tuple[int, int]):
        """
        Crop the data to a given shape, centered.
        """
        from .fft_utils import crop_to
        self.apply(
            lambda data: crop_to(data, shape=shape),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        )

    def shift(self, dx:float, dy: float, no_fractional:bool = False):
        """
        Shift the data by (dx, dy) pixels.
        Positive dx shifts to the right, positive dy shifts down.

        Parameters
        ----------
        dx, dy: float
            The shift in pixels. Can be fractional.
        no_fractional: bool
            If True, only apply the integer part of the shift, and ignore the fractional part.
        """
        from .fft_utils import shift_image
        self.apply(
            lambda data: shift_image(data, dx=dx, dy=dy, no_fractional = no_fractional),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        )

    def center(self, no_fractional:bool = True):
        """
        Center the star in the image using a 2D gaussian fit.
        """ 
        assert self.ndim == 2, "Centering is only implemented for 2D images."
        from .fft_utils import find_star_position
        dx, dy = find_star_position(self.data, centered = True)
        self.shift(-dx, -dy, no_fractional=no_fractional)

    def align(self, image_array2d:np.ndarray, no_fractional:bool = True):
        """
        Align the star in the image to the star in the provided image.
        """
        assert self.ndim == 2, "Alignement is only implemented for 2D images."
        from .fft_utils import get_optimal_shift
        dx, dy = get_optimal_shift(image_array2d, self.data)
        self.shift(dx, dy, no_fractional=no_fractional)

    
    
    # ---------------- #
    # !-- Wrappers --! #
    # ---------------- #

    def is_target(self, name:str) -> bool:
        """
        Check wether the target name matches the given name.
        """
        return oplanet.is_star_alias(self._target, name)
    

    # ---------- #
    # !-- IO --! #
    # ---------- #

    def nice_filename(self) -> str:
        """
        Returns a nice filename for the fits file, so that it becomes more
        readable and easier to query.
        """
        # 1. Build the output filename
        # build output filename
        target_name = f'target-{self.target.lower().replace(" ", "-").replace("_", "-")}'
        obs_number = f"obs-{self.observation_number}"
        subarray = f"sub-{self.subarray.lower()}"
        date_obs = f"date-{self.observation_date}"
        filter_name = f"filter-{self.filter.lower()}"
        pid = f"pid-{self.pid}"
        dither = f"dither-{str(self.dither_i) if self.dither else 'none'}"
        unique_id = f"uid-{self.unique_observation_id}"
        suffix = f"{self.type}.fits"
        filename = "_".join([
            f"jwst-{self.detector.lower()}",
            pid,
            filter_name,
            target_name,
            obs_number,
            date_obs,
            subarray,
            dither,
            unique_id,
            suffix
        ])
        return filename
    
    @staticmethod
    def get_info_from_filename(nice_filename:str) -> dict:
        """
        Extracts the information from a nice filename generated by the `nice_filename()` method, and returns it as a dictionnary.
        """
        filename_parts = nice_filename.split("_")
        filename_values = [
            part.split("-", 1)[1] if "-" in part else part
            for part in filename_parts
        ]
        keys = ["instrument", "pid", "filter", "target", "obs_number", "date", "subarray", "dither", "unique_id", "type"]
        info = dict(zip(keys, filename_values))
        info["type"] = info["type"].split(".")[0] # remove .fits
        info["obs_number"] = int(info["obs_number"])
        info["pid"] = int(info["pid"])
        return info
    
    @staticmethod
    def find_files(
        folder:str,
        target_name:str | None = None,
        filter_name:str | None = None,
        pid:int | None = None,
        observation_number:int | None = None,
        subarray:str | None = None,
        date:str | None = None,
        type:Literal["uncal", "rate", "cal", "rateints", "calints", "group"] | None = None
    ) -> list[str]:
        """
        In a given folder, find all the JWST fits files that match the given criteria,
        provided that these files have been renamed with the `nice_filename()` method.

        Parameters
        ----------
        folder: str
            The folder in which to search for the files.
        target_name: str | None
            The name of the target to match. If None, matches all targets.
        filter_name: str | None
            The name of the filter to match. If None, matches all filters.
        pid: int | None
            The pipeline ID to match. If None, matches all pipeline IDs.
        observation_number: int | None
            The observation number to match. If None, matches all observation numbers.
        subarray: str | None
            The subarray to match. If None, matches all subarrays.
        date: str | None
            The date to match. If None, matches all dates.
        type: Literal["uncal", "rate", "cal", "rateints", "calints", "group"] | None
            The type of the file to match. If None, matches all types.
        """
        assert os.path.isdir(folder), f"Folder {folder} does not exist."
        # 1. List all files in the folder
        all_files = os.listdir(folder)
        # 2. Filter files that match the criteria
        shallow_matching_files = []
        # first we simply check "in" for some of the parameters
        for filename in all_files:
            if pid is not None and f"pid-{pid}" not in filename:
                continue
            if filter_name is not None and f"filter-{filter_name.lower()}" not in filename:
                continue
            if observation_number is not None and f"obs-{observation_number}" not in filename:
                continue
            if subarray is not None and f"sub-{subarray.lower()}" not in filename:
                continue
            if date is not None and f"date-{date}" not in filename:
                continue
            if not filename.startswith("jwst-"):
                continue
            if not filename.endswith(f"{{type.lower()}}.fits"):
                continue
            shallow_matching_files.append(filename)

        # 3. Do a second, more precise filtering
        matching_files = []
        for filename in shallow_matching_files:
            if not filename.endswith(".fits"):
                continue
            try:
                info = JFits.get_info_from_filename(filename)
                if target_name is not None and not oplanet.is_star_alias(info["target"].upper(), target_name.upper()):
                    continue
                if filter_name is not None and info["filter"].lower() != filter_name.lower():
                    continue
                if pid is not None and info["pid"] != pid:
                    continue
                if observation_number is not None and info["obs_number"] != observation_number:
                    continue
                if subarray is not None and info["subarray"].lower() != subarray.lower():
                    continue
                if date is not None and info["date"] != date:
                    continue
                if type is not None and info["type"] != type:
                    continue
                matching_files.append(os.path.join(folder, filename))
            except Exception as e:
                continue # skip files that do not match the nice filename format
        return matching_files
    



if __name__ == "__main__":
    
    cal_file = "/home/jwehrung/Documents/code/mirix/mirix_rdi/mirix_rdi/data/jw03730004001_03101_00001-seg004_mirimage_cal.fits"
    rate_file = "/home/jwehrung/Documents/code/mirix/mirix_rdi/mirix_rdi/data/jw03730004001_03101_00001-seg004_mirimage_rate.fits"
    
    jfits_cal = JFits(cal_file)
    jfits_rate = JFits(rate_file)

    jfits_cal.display()
    jfits_rate.display()

    filename_dict = jfits_cal.get_info_from_filename(jfits_cal.nice_filename())
    Message("Filename info", "?").list(filename_dict)