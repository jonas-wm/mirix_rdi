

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


    def align2north(
        self,
        image_array2d: np.ndarray
    ) -> np.ndarray:
        """
        Rotates the image, assumed to have the same orientation as the present `JFits` object,
        (for instance residuals) to align with north up, east left, based on the WCS of the present
        `JFits` object.

        Can be an image of any dimension, only the last two dimensions will be rotated.
        """
        from scipy.ndimage import rotate

        # Use a reference pixel near the image center, then measure the local
        # sky direction of +North in pixel space from the WCS.
        x0 = (image_array2d.shape[1] - 1) / 2
        y0 = (image_array2d.shape[0] - 1) / 2

        sky0 = SkyCoord.from_pixel(x0, y0, self.wcs)
        sky_north = sky0.directional_offset_by(0 * u.deg, 1 * u.arcsec)
        xN, yN = sky_north.to_pixel(self.wcs)

        north_vec = np.array([xN - x0, yN - y0])

        # Angle between the measured north direction and the positive vertical axis.
        # Rotating by this angle puts north up and east left.
        rotation_angle_deg = np.degrees(np.arctan2(north_vec[0], north_vec[1]))

        return rotate(
            image_array2d,
            -rotation_angle_deg, # scipy convention
            reshape=False,
            order=1,
            mode='constant',
            cval=np.nan,
            prefilter=True,
            axes=(-2, -1)
        )


    # -------------------------- #
    # !-- Combine N Collapse --! #
    # -------------------------- #

    @staticmethod
    def concatenate_segments(segments:list['JFits'], collapse_if_2d:bool = False) -> 'JFits':
        """
        Concatenates multiple segments of the same observation
        into a single JFits object, by concatenating the data and all the extensions along
        axis -3 (the integration axis).

        Careful, this will modifiy in place one of the segments.

        Parameters
        ----------
        segments: list of JFits
            The segments to concatenate. Must all correspond to the same observation, and be of the same
            type (uncal, rate, cal, rateints or calints).
        collapsed_if_2d: bool
            If the data is 2D initially, combine segments by averaging instead of concatenating,
            in order to get as output a 2D image instead of a 3D cube.
        """

        # 1. Check that all segments correspond to the same observation
        assert all(seg.unique_observation_id == segments[0].unique_observation_id for seg in segments), "All segments must have the same observation id. Cannot combine them."
        assert all(seg.type == segments[0].type for seg in segments), "All segments must have the same type (uncal, rate, cal, rateints or calints). Cannot combine them."
        assert all(seg.ndim == segments[0].ndim for seg in segments), "All segments must have the same number of dimensions. Cannot combine them."

        # 2. Sort segments by their segment index
        segments = sorted(segments, key=lambda seg: seg.segment_index)

        # 3. Create the result file (a copy of the first segment)
        result = segments[0].copy()
        collapse = collapse_if_2d and result.ndim == 2
        if collapse:
            integration_counts = np.array([seg.integration_count for seg in segments])
            weights = integration_counts / np.sum(integration_counts)

        # 4. Concatenate the data and all the extensions along axis -3 (data might be 2, 3 or 4D).
        data_exts = [
            ext for ext in ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
            if ext in result.hdul
        ]
        for ext in data_exts:
            arrays_to_concat = [seg._get_data(ext) for seg in segments]
            if result.ndim == 2:
                arrays_to_concat = [arr.reshape(1, *arr.shape) for arr in arrays_to_concat]
            concatenated_array = np.concatenate(arrays_to_concat, axis=-3)
            result.hdul[ext].data = concatenated_array
        
        # 5. Collapse to 2D if needed
        if collapse:
            for ext in data_exts:
                data = result._get_data(ext)
                if ext == 'SCI':
                    collapsed_data = np.sum(data * weights.reshape(-1, 1, 1), axis=-3)
                elif ext == "ERR":
                    var = data**2
                    collapsed_var = np.sum(var * weights.reshape(-1, 1, 1)**2, axis=-3)
                    collapsed_data = np.sqrt(collapsed_var)
                elif ext == 'DQ':
                    collapsed_data = np.bitwise_or.reduce(data.astype(np.uint32), axis=-3)
                else:
                    collapsed_data = np.sum(data * weights.reshape(-1, 1, 1)**2, axis=-3)
                result.hdul[ext].data = collapsed_data
        
        # 6. Update the header to signify that there aren't mulitple segments anymore.
        total_nints = sum([jf.hdul['SCI'].data.shape[0] for jf in segments])

        result.hdul[0].header['EXSEGTOT'] = 1
        result.hdul[0].header['EXSEGNUM'] = 1
        result.hdul[0].header['INTSTART'] = 1
        result.hdul[0].header['INTEND'] = total_nints

        return result
    

    def collapsed(
        self,
        dim: int = -3
    ) -> "JFits":
        """
        Collapses the data by averaging along the specified dimension (default is -3, the integration axis), and propagating the uncertainties accordingly.
        Does not modify the original object.
        """
        self = self.copy() # avoid modifying the original object

        # check that the dimension to collapse is valid
        if dim < 0:
            dim = self.ndim + dim
        assert 0 <= dim < self.ndim, f"Invalid dimension {dim} for data with {self.ndim} dimensions."
        # get the number of elements along the dimension to collapse
        n = self.data.shape[dim]

        for ext in ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']:
            if ext in self.hdul:
                data = self.hdul[ext].data
                if ext == 'SCI':
                    # for the data, we simply take the mean
                    collapsed_data = np.nanmean(data, axis=dim)
                elif ext == 'ERR':
                    var = np.nansum(data**2, axis=dim) / n**2 # var of the mean is the sum of the vars divided by n^2
                    collapsed_data = np.sqrt(var)
                else:
                    # for the variance extensions, we sum the variances and divide by n^2
                    collapsed_data = np.nansum(data, axis=dim) / n**2
                self.hdul[ext].data = collapsed_data
                
        if 'DQ' in self.hdul:
            self.hdul['DQ'].data = np.bitwise_or.reduce(self.hdul['DQ'].data.astype(np.uint32), axis=dim)
        
        return self
    

    # ------------------------- #
    # !-- Error Propagation --! #
    # ------------------------- #

    def __add__(self, other: "JFits") -> "JFits":
        """
        Add two JFits objects together while propagating uncertainties.
        """

        if not isinstance(other, JFits) and other == 0:
            return self.copy() # adding zero returns a copy of self --> support for sum()

        assert isinstance(other, JFits), "Can only add JFits objects."
        assert self.data.shape == other.data.shape, "Data shapes must match for addition."
        result = self.copy()
        result.data = self.data + other.data
        result.hdul['ERR'].data = np.sqrt(self.data_error**2 + other.data_error**2)
        # add all variances as well
        for ext in ['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']:
            if ext in self.hdul and ext in other.hdul:
                result.hdul[ext].data = self.hdul[ext].data + other.hdul[ext].data
        # combine DQ as well
        if 'DQ' in self.hdul and 'DQ' in other.hdul:
            result.hdul['DQ'].data = np.bitwise_or(self.hdul['DQ'].data.astype(np.uint32), other.hdul['DQ'].data.astype(np.uint32))
        return result

    __radd__ = __add__  # support sum()

    def __mul__(self, scalar: float) -> "JFits":
        """
        Multiply JFits data by a scalar while propagating uncertainties.
        """
        assert isinstance(scalar, (int, float)), "Can only multiply by a scalar."
        assert self.data.shape == self.data.shape, "Data shapes must match for multiplication."
        result = self.copy()
        result.data = self.data * scalar
        result.hdul['ERR'].data = self.data_error * abs(scalar)
        # scale all variances as well
        for ext in ['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']:
            if ext in self.hdul:
                result.hdul[ext].data = self.hdul[ext].data * (scalar ** 2)
        # DQ doesn't change!
        return result
    
    def __sub__(self, other: "JFits") -> "JFits":
        """
        Subtract two JFits objects while propagating uncertainties.
        """
        # we use multiplication by -1 and addition
        return self + (other * -1)
    
    def __truediv__(self, scalar: float) -> "JFits":
        """
        Divide JFits data by a scalar while propagating uncertainties.
        """
        assert isinstance(scalar, (int, float)), "Can only divide by a scalar."
        assert scalar != 0, "Cannot divide by zero."
        return self * (1 / scalar)
    
    @staticmethod
    def min(jfits_list: list["JFits"]) -> "JFits":
        """
        Returns a JFits object containing the minimum value at each pixel
        across a list of JFits objects.
        
        Uncertainties are propagated by taking the uncertainty from the
        JFits that provided the minimum value at each pixel.
        """
        assert len(jfits_list) > 1, "At least two JFits objects are required."
        shapes = [jf.data.shape for jf in jfits_list]
        assert all(s == shapes[0] for s in shapes), "All JFits data must have the same shape."
        
        # Stack data arrays
        data_stack = np.array([jf.data for jf in jfits_list])
        min_data = np.min(data_stack, axis=0)
        
        # Create result JFits
        result = jfits_list[0].copy()
        result.data = min_data
        
        # Propagate uncertainties
        for ext in ['ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']:
            if not all(ext in jf.hdul for jf in jfits_list):
                continue # skip this extension if it's not present in all JFits
            # iterate over the indices of result
            for index in np.ndindex(result.data.shape):
                # Find which JFits had the minimum value at this index
                for jf in jfits_list:
                    if jf.data[index] == min_data[index]:
                        if ext in jf.hdul:
                            result.hdul[ext].data[index] = jf.hdul[ext].data[index]
                        break
            result.hdul[ext].data = result.hdul[ext].data
    
    @staticmethod
    def max(jfits_list: list["JFits"]) -> "JFits":
        """
        Returns a JFits object containing the maximum value at each pixel
        across a list of JFits objects.
        
        Uncertainties are propagated by taking the uncertainty from the
        JFits that provided the maximum value at each pixel.

        Uses minimum function after multiplying by -1.
        """
        neg_jfits_list = [jf * -1 for jf in jfits_list]
        neg_max_jf = JFits.min(neg_jfits_list)
        return neg_max_jf * -1
    
    @staticmethod
    def mean(jfits_list: list["JFits"]) -> "JFits":
        """
        Returns a JFits object containing the mean value at each pixel
        across a list of JFits objects.
        
        Uncertainties are propagated by taking the quadrature sum of
        uncertainties divided by the number of JFits.
        """
        return sum(jfits_list) / len(jfits_list)
    
    @staticmethod
    def median(jfits_list: list["JFits"]) -> "JFits":
        """
        Returns a JFits object containing the median value at each pixel
        across a list of JFits objects.
        
        For this, takes the mean and propagates as for the mean, an proceeds to mulitply
        every uncertainty by sqrt(pi/2) to account for the median vs mean difference.
        """
        out = JFits.mean(jfits_list)
        # correct propagation for errors
        out.hdul['ERR'].data = out.hdul['ERR'].data * np.sqrt(np.pi / 2)
        # correct variances as well
        for ext in ['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']:
            if ext in out.hdul:
                out.hdul[ext].data = out.hdul[ext].data * (np.pi / 2)
                
        # replace data by median
        data_stack = np.array([jf.data for jf in jfits_list])
        out.data = np.median(data_stack, axis=0)
        return out
    
    @staticmethod
    def apply_rdi(image_jfits:"JFits", reference_jfits:"JFits", mask: np.ndarray = None, allow_intercept:bool = True) -> "JFits":
        """
        Apply Reference Differential Imaging (RDI) by subtracting the reference image from the science image. Finds the optimal scaling factor to minimize the residuals.
        Unlike the standard `apply_rdi` function, this one propagates uncertainties.

        Parameters
        ----------
        image_jfits : JFits
            The science image JFits object.
        reference_jfits : JFits
            The reference image JFits object.
        mask : np.ndarray, optional
            A boolean mask to define the region for scaling factor calculation. If None, uses the entire image.
        allow_intercept : bool, optional
            Whether to allow for a non-zero intercept in the scaling. Default is True.

        Returns
        -------
        JFits
            The residual JFits object after RDI subtraction, with error propagated.
        """
        if mask is None:
            mask = np.ones_like(image_jfits.data, dtype=bool)
        
        if allow_intercept:
            image_jfits = image_jfits.copy()
            reference_jfits = reference_jfits.copy()
            image_jfits.data = image_jfits.data - np.mean(image_jfits.data[mask])
            reference_jfits.data = reference_jfits.data - np.mean(reference_jfits.data[mask])
        
        scale_factor = np.sum(image_jfits.data[mask] * reference_jfits.data[mask]) / np.sum(reference_jfits.data[mask]**2)
        return image_jfits - scale_factor * reference_jfits


    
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

    jfits_rate.display_header()