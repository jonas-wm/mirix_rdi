
import os
from oakley import *
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import SkyCoord
import copy
import numpy as np
import datetime
from .decorators import check_imports, check_paths
from typing import Literal
from .rgrid import RGrid
from pathlib import Path
import io
from oplanet import *


from astropy.wcs import FITSFixedWarning
import warnings

warnings.simplefilter("ignore", FITSFixedWarning)

import oplanet

from .rdi_utils import apply_brdi, apply_mrdi, apply_wrdi
from .pca_utils import apply_pca
from .cc_utils_old import extrapolate_detlim


class JFits:
    """
    A class to open JWST fits files, load and save file, and extract data easily and propagate uncertainties
    efficiently.

    Can handle UNCAL, RATE, RATEINT, CAL and CALINTS files.

    Intended to be used with MIRI, if used with other innstruments, some methods and properties
    might not work.
    """
    

    def __init__(self, filepath:str, memmap:bool = False):
        """
        Loads a JWST fits file and initializes the JFits object.

        Parameters
        ----------
        filepath: str
            The path to the fits file. Must end with `_uncal.fits`, `_rate.fits`, `_rateints.fits`, `_cal.fits` or `_calints.fits`.
            Expected to be outputs of the JWST pipeline.
        memmap: bool
            Wether to load the data to RAM (faster to use it, recommend) or leave it on the disk
            (slower to use the data, faster to access the header and metadata, less RAM usage).
        """
        self._memmap = memmap
        assert os.path.isfile(filepath), f"File {filepath} does not exist."
        self._filepath = filepath
        self.hdul = fits.open(filepath, memmap=memmap)            

        if "REFOUT" in self.hdul:
            del self.hdul["REFOUT"] # let's not use this for now
        if "GROUP" in self.hdul:
            del self.hdul["GROUP"] # let's not use this for now
        
        self.miri_coronagraph_centers = {
            "F1065C": [120.25, 112.03], # x, y relative to bottom left
            "F1140C": [119.77, 112.16], # x, y relative to bottom left
            "F1550C": [119.71, 113.28], # x, y relative to bottom left
        }
        # make them relative to image center
        for key in self.miri_coronagraph_centers.keys():
            self.miri_coronagraph_centers[key] = np.array(self.miri_coronagraph_centers[key]) - self.image_center

        # find the target (before cropping and shifting moves it around)
        try:
            to = self.target_offset # call the getter
            if self.is_miri_coronagraphy:
                self.target_offset = self.miri_coronagraph_centers[self.filter.upper()] * self.pixel2arcsec
        except ValueError:
            # if WCS has not been consturcted by the pipelin yet
            self._target_offset = np.array((0.0, 0.0))


    def __eq__(self, other) -> bool:
        """
        Checks if two JFits objects are equal. They are considered equal if they have the same filepath.
        """
        if not isinstance(other, JFits):
            return False
        return self._filepath == other._filepath

    def __hash__(self) -> int:
        """
        Returns a hash of the JFits object, based on the filepath.
        """
        return hash(self._filepath)

    def copy(self) -> 'JFits':
        """
        Wrapper around deepcopy.
        """
        return copy.deepcopy(self)
    
    def _get_data(self, ext:str) -> np.ndarray:
        """
        Loads the data from the specified extension. If the extension is not present, returns an array of NaNs
        with the same shape as the data in the primary extension.
        However, if the extension is DQ and is not present, an array of zeros is
        returned instead (meaning not flagged).
        """
        assert isinstance(ext, str), f"Extension name must be a string, got {type(ext)}"
        if ext=="DQ":
            if not ext in self.hdul:
                return np.zeros_like(self.data, dtype=np.uint32)
            else:
                # fill nans with zeros
                # might be dangerous, idk, let's do it this way for now
                return np.where(np.isnan(self.hdul[ext].data), 0, self.hdul[ext].data).astype(np.uint32)

        if not ext in self.hdul:
            return np.full_like(self.data, np.nan)
        return self.hdul[ext].data
    
    def _set_data(self, ext:str, new_data:np.ndarray, _ignore_shape:bool=False) -> None:
        """
        Sets the data of the specified extension to the new data. If the extension
        is not present, does nothing.
        """
        assert isinstance(ext, str), f"Extension name must be a string, got {type(ext)}"
        assert isinstance(new_data, np.ndarray), f"New data must be a numpy array, got {type(new_data)}"
        if not ext in self.hdul:
            return # extension not present, do nothing
        if not _ignore_shape:
            assert new_data.shape == self.data.shape, f"New data shape {new_data.shape} does not match original data shape {self.data.shape} for extension {ext}."
        
        self.hdul[ext].data = new_data
        
    def __str__(self) -> str:
        return f"JFits[{cstr(self.target):r}|{self.observation_number}|{self.observation_date}]"

    def __repr__(self) -> str:
        return f"<{str(self)} from {cstr(os.path.basename(self._filepath))}>"


    def apply(
        self,
        func,
        on_extensions:list[str]=None,
        skip_extensions:list[str]=['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES'],
        ignore_shape:bool=False
    ) -> None:
        """
        In place modification of the data present in the specified extensions, by applying
        a given function to them.

        Parameters
        ----------
        func: function
            The function to apply to the data. Must take a numpy array as input and return a
            numpy array of the same shape. 
        on_extensions: list[str]
            The extensions on which to apply the function. If None, applies to all data
            extensions.
        skip_extensions: list[str]
            The extensions to skip when applying the function. If None, applies to all
            data extensions.
        ignore_shape: bool
            This is a safeguard to prevent accidentally changing the shape of the data.
            Deactivate if you wish to apply a function that changes the shape of the data
            (set to True).
    
        Notes
        -----
        If a non-existing extension is specified, it is skipped by the `apply` method.

        `on_extensions` and `skip_extensions` are applied in order: if an extension is
        present in both lists, it is first selected by `on_extensions`, then skipped
        by `skip_extensions`, so the function is not applied to it.
        
        """
        for ext in list(self.hdul):
            if on_extensions is not None and ext.name not in on_extensions:
                continue
            if skip_extensions is not None and ext.name in skip_extensions:
                continue

            new_data = func(self._get_data(ext.name))
            self._set_data(ext.name, new_data, _ignore_shape=ignore_shape)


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
        for ext in list(self.hdul):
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
                ndim = self.get_ext_ndim(ext_name) # let's avoid loading the data
                if ndim == 0:
                    shape_str = "(/)"
                else:
                    shape_str = str(self.get_ext_shape(ext_name))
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

    def info(self) -> None:
        """
        Displays the HDU list of the fits file.
        """
        info_dict = {}
        for ext in list(self.hdul):
            info_string = f"{cstr(type(self.hdul[ext]).__name__):g} --> "
            data = self.hdul[ext].data
            if data is None:
                info_string += "(/)"
            else:
                # count how many nans
                try:
                    n_nans = np.isnan(data).sum()
                    n_tot = data.size
                    n_nans_string = f"<{n_nans}/{n_tot} NaNs>"
                except TypeError:
                    n_nans_string = ""

                info_string += f"{data.shape} [{data.dtype}] {n_nans_string}"
            info_dict[ext.name] = info_string


        Message(f"JFits[{cstr(self.target):c}|{self.observation_number}|{self.observation_date}]", "?").list(info_dict)
        

    # ------------ #
    # !-- Data --! #
    # ------------ #
    
    @property
    def data(self) -> np.ndarray: return self._get_data('SCI')
    
    @data.setter
    def data(self, new_data:np.ndarray) -> None: return self._set_data('SCI', new_data)
    
    @property
    def shape(self) -> tuple[int]: return self.get_ext_shape('SCI')

    @property 
    def ndim(self) -> int: return self.get_ext_ndim('SCI')
    
    def get_ext_ndim(self, ext:str) -> int:
        """
        Returns the number of dimensions of the data in the specified extension. Returns 0 if the extension is not present.
        """
        if not self._memmap:
            if self.hdul[ext].data is None:
                return 0
            return self.hdul[ext].data.ndim
        if not ext in self.hdul:
            return 0
        return self.hdul[ext].header["NAXIS"]
    
    def get_ext_shape(self, ext:str) -> tuple[int]:
        """
        Returns the shape of the data in the specified extension. Returns an empty tuple if the extension is not present.
        """
        if not self._memmap:
            return self.hdul[ext].data.shape
        if not ext in self.hdul:
            return ()
        ndim = self.get_ext_ndim(ext)
        if ndim == 0:
            return ()
        return tuple(self.hdul[ext].header[f"NAXIS{i}"] for i in range(1, ndim+1))

    @property
    def error(self) -> np.ndarray: return self._get_data('ERR')
    

    # -------------- #
    # !-- Errors --! #
    # -------------- #

    @property
    def var_read(self) -> np.ndarray: return self._get_data('VAR_RNOISE')
    
    @property
    def var_poisson(self) -> np.ndarray: return self._get_data('VAR_POISSON')
    
    @property
    def var_flat(self) -> np.ndarray: return self._get_data('VAR_FLAT')

    @property
    def noise(self) -> np.ndarray: return self.error
    
    @property
    def photon_noise(self) -> np.ndarray: return np.sqrt(self.var_poisson)

    @property
    def read_noise(self) -> np.ndarray: return np.sqrt(self.var_read)

    @property
    def flat_noise(self) -> np.ndarray: return np.sqrt(self.var_flat)

    @property
    def dq(self) -> np.ndarray: return self._get_data('DQ')
    
    @property
    def gdq(self) -> np.ndarray:
        """
        Group data quality. Only available for ramp files.
        """
        return self._get_data('GROUPDQ')
    
    @property
    def pdq(self) -> np.ndarray:
        """
        Pixel data quality. Only available for ramp files.
        """
        return self._get_data('PIXELDQ')
        

    # -------------- #
    # !-- Header --! #
    # -------------- #

    @property
    def header(self) -> str: return self.hdul[0].header
    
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
    def group_time_s(self) -> float:
        """
        Returns the duration of 1 group in seconds, rounded to the 3rd decimal.
        """
        return round(float(self.hdul[0].header['TGROUP']), 3)
    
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
    def filter_id(self) -> str:
        """
        Returns the full filter ID (for instance "JWST/MIRI.F1140C").
        """
        return f"JWST/{self.instrument_configuration['instrument']}.{self.filter}"
    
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
        return self.dither_n > 1
    
    @property
    def dither_i(self) -> int:
        """
        Returns the dither position index (0-based). This returns -1 if no dithering.
        """
        return self.hdul[0].header.get('PATT_NUM', 1) - 1
    
    @property
    def dither_n(self) -> int:
        """
        Returns the total number of dither positions. This returns 1 if no dithering.
        """
        return self.hdul[0].header.get('NUMDTHPT', 1)

    @property
    def dither_offset(self) -> np.ndarray:
        """
        Returns the dither position offset in arcseconds (x, y), 
        relative to the expected position of the target in the image.
        """
        if not self.dither:
            return np.array((0.0, 0.0))
        return np.array((self.header["XOFFSET"], self.header["YOFFSET"]))

    @property
    def _tpos_pix(self) -> np.ndarray:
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
        y_center, x_center = (np.array(self.shape[-2:]) - 1) / 2
        return np.array((x_center, y_center))

    @property
    def target_offset(self) -> np.ndarray:
        """
        Returns the offset of the target from the center of the image, in arcseconds.
        This already includes any potential dithering. This value is updated whenever
        the "shift" method is called.
        """
        if hasattr(self, "_target_offset"):
            return self._target_offset

        # 1. Get the pixel position of the target in the initial image
        target_pos_pix = self._tpos_pix

        # 2. Get the image center
        image_center_pix = (np.array(self.shape[-2:]) - 1) / 2

        # 3. Compute the offset and convert to arcseconds
        self._target_offset = (target_pos_pix - image_center_pix) * self.pixel2arcsec
        return self._target_offset

    @target_offset.setter
    def target_offset(self, new_offset:np.ndarray) -> None:
        """
        Sets the offset of the target from the center of the image, in arcseconds.
        This should already include any potential dithering. This value is updated whenever
        the "shift" method is called.
        """
        assert isinstance(new_offset, np.ndarray), f"New offset must be a numpy array, got {type(new_offset)}"
        assert new_offset.shape == (2,), f"New offset must be a 2D vector, got shape {new_offset.shape}"
        self._target_offset = new_offset
    
    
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
    
    @property
    def is_miri_coronagraphy(self) -> bool:
        """
        Returns True if the observation is a MIRI coronagraphy observation, False otherwise.
        """
        return self.filter.upper() in self.miri_coronagraph_centers.keys()

    @property
    def is_nircam_coronagraphy(self) -> bool:
        """
        Returns True if the observation is a NIRCam coronagraphy observation, False otherwise.
        """
        return self.hdul[0].header.get('CORONMSK', 'NONE').strip().upper() != 'NONE'
    
    @property
    def original_directory(self) -> list[str]:
        """
        Returns the original directories of the file if it has
        been moved around by `mirix_rdi`.
        """
        if not "ORIGDIR" in self.hdul[0].header:
            return []
        return self.hdul[0].header["ORIGDIR"].split(",")

    @property
    def ismiri(self) -> bool:
        """
        Returns True if the observation is a MIRI observation, False otherwise.
        """
        return self.hdul[0].header['INSTRUME'].strip().lower() == "miri"

    @property
    def isnircam(self) -> bool:
        """
        Returns True if the observation is a NIRCam observation, False otherwise.
        """
        return self.hdul[0].header['INSTRUME'].strip().lower() == "nircam"
    
    @property
    def instrument_configuration(self) -> dict:
        """
        Returns information about the instrument configuration
        depending on wether the observation is MIRI or NIRCam.
        """
        instrument = self.hdul[0].header['INSTRUME'].strip()
        filter = self.filter

        if instrument.lower() == "miri":
            return {
                "instrument": instrument,
                "detector": self.detector,
                "filter": filter,
                "coronagraphy": self.is_miri_coronagraphy,
                "coronagraphic_mask": self.hdul[0].header.get('CORONMSK', 'NONE').strip(),
                "pixel2arcsec": 0.11
            }
        elif instrument.lower() == "nircam":
            channel = self.hdul[0].header["CHANNEL"].strip()
            if channel == "SHORT":
                pixel2arcsec = 0.031        
            elif channel == "LONG":
                pixel2arcsec = 0.063
            else:
                raise ValueError(f"Unknown NIRCam channel: {channel}")
            return {
                "instrument": instrument,
                "detector": self.detector,
                "filter": filter.lower(),
                "coronagraphy": self.is_nircam_coronagraphy,
                "coronagraphic_mask": "MASK"+self.hdul[0].header.get('CORONMSK', 'NONE').strip()[5:], # MASKA335M => MASK335M
                "pupil": self.hdul[0].header.get('PUPIL', 'NONE').strip(),
                "pixel2arcsec": pixel2arcsec,
                "module": self.hdul[0].header.get('MODULE', 'NONE').strip().lower(),
                "channel" : channel.lower(),
            }
        else:
            raise ValueError(f"Unknown instrument: {instrument}")

    @property
    def pixel2arcsec(self) -> float:
        """
        Returns the pixel scale in arcseconds/pixel, depending on the instrument and filter.
        """
        return self.instrument_configuration["pixel2arcsec"]


    # --------------------------- #
    # !-- Saturation fraction --! #
    # --------------------------- #

    def get_saturation_fraction(self, stellar_flux_jy: float = None, T_eff: float = 5000) -> float:
        """
        Returns the saturation fraction of the highest intensity pixel in the image,
        based on the shape of a synthetic PSF for the given filter and the expected number of electrons
        given the integration time and stellar flux.

        Parameters
        ----------
        stellar_flux_jy: float
            The expected stellar flux in Jy. If None, the flux of the star is retrieved from Vizier.
        T_eff: float
            Argument passed to the flux estimate from Vizier. The effective temperature of the star in Kelvin. Default is 5000 K.
            This will lead to the fit of a blackbody curve at that temeprature. At MIRI wavelengths, the result is actually
            independant of the star temeprature.

        Notes
        -----
        This estimated number of electrons as well as the saturation limit are rough estimates,
        the result might not be 100% accurate, and might be above `1.0`.

        We saturation limit is set to `2e5` electrons for MIRI and `1e5` electrons for NIRCam.
        For NIRCam, this number should depend on the detector (short or long) but this function's
        main objective is to have a number proportional to the saturation fraction, not an exact value.

        This function is intended to work even if the data isn't loaded, which enables its use
        through the `jwst` data reduction pipeline.

        """
        sfilter = SFilter(self.filter_id)

        # 0. Set saturation limit
        if self.ismiri:
            saturation_limit = 2e5
        else:
            saturation_limit = 1e5

        # 1. Get the stellar flux in Jy if not provided
        if stellar_flux_jy is None:
            stellar_flux_jy = get_photometry_jy(
                self._target, # this one is supposed to be simbad resolvable
                self.filter_id,
                T_eff=T_eff
            )

        # 2. Get the max pixel flux value
        from .psf_utils import get_psf
        from .conversion_utils import convert_jy_to_wm2m
        psf = get_psf(
            self.filter,
            oversample=4 if self.is_miri_coronagraphy else 1, # for coronagraphy, we need a higher oversampling to get the center right
            downsample_factor=4 if self.is_miri_coronagraphy else 1,
            _remove_coronagraphic_mask=True,
            fov_pixels=50
        )
        max_flux_pixel = psf.max()
        max_flux_pixel_jy = stellar_flux_jy * max_flux_pixel
        max_flux_pixel_wm2m = convert_jy_to_wm2m(
            wavelength = sfilter.wl_pivot,
            flux_jy = max_flux_pixel_jy
        )

        # 3. Get the number of electrons for that pixel value
        integration_time = self.integration_time_s
        n_electrons = sfilter.get_nphotons( # func name is a lie, it actually returns electrons
            flux = max_flux_pixel_wm2m,
            A = 25.4, # m^2
            exposure_time = integration_time
        )

        return n_electrons / saturation_limit
    

    # ---------- #
    # !-- ID --! #
    # ---------- #

    @property
    def exposure_i(self) -> int: return int(self.hdul[0].header['EXPOSURE'])

    @property
    def unique_observation_id(self) -> str:
        """
        Unique observation ID (the one form the fits file, but with the dither index and observation number
        to make it truely unique for each segment of each observation).

        To get the unique ID from the fits files, use `jfits.unique_observation_id.rsplit('d', 1)[0]`.
        """
        return self.hdul[0].header['OBS_ID'].strip() + "d" + (str(self.dither_i) if self.dither else '0') + "o" + str(self.observation_number) + self.filter.lower() + f"e" + str(self.exposure_i)
    
    @staticmethod
    def get_unique_observation_ID(filepath:str) -> str:
        """
        For a given filepath, returns the unique observation ID, loaded from the header, without
        loading the full data.
        """
        header = fits.getheader(filepath, ext=0)
        dither_i = header.get('PATT_NUM', 1) - 1 if header.get('PATTTYPE', 'NONE').strip() != 'NONE' else 0
        return header['OBS_ID'].strip() + "d" + (str(dither_i) if dither_i else '0') + "o" + str(header['OBSERVTN'])

    @staticmethod
    def get_segment_number(filepath:str) -> int:
        """
        For a given filepath, returns the segment number, loaded from the header, without
        loading the full data.
        """
        header = fits.getheader(filepath, ext=0)
        return header.get('EXSEGNUM', 1) - 1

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
        if self.unit.lower() =="jy/pixel":
            return # alreay in jy per pixel
        assert "mjy/sr" in self.unit.lower(), f"Data is not in 'MJy/sr', cannot convert to Jy/pixel. Current unit: {self.unit}"

        from .conversion_utils import convert_Mjysr_to_jypxl
        _convert = lambda x: convert_Mjysr_to_jypxl(x, self.pixel2arcsec)
        self.apply(_convert, on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT'])
        self.apply(_convert, on_extensions=['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']) # all are var -> need to apply a second time
        self.hdul[1].header['BUNIT'] = 'Jy/pixel'

    def toMJysr(self) -> None:
        """
        Converts the data from Jy/pixel to MJy/sr, in place.
        """
        if self.unit.lower() == "mjy/sr":
            return # alreay in mjy per sr
        assert "jy/pixel" in self.unit.lower(), f"Data is not in 'Jy/pixel', cannot convert to MJy/sr. Current unit: {self.unit}"

        from .conversion_utils import convert_Mjysr_to_jypxl
        _convert = lambda x: x / convert_Mjysr_to_jypxl(1, self.pixel2arcsec) # we apply inverse transofrm, and everything is linear
        self.apply(_convert, on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT'])
        self.apply(_convert, on_extensions=['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']) # all are var -> need to apply a second time
        self.hdul[1].header['BUNIT'] = 'MJy/sr'
        
    def remove_negative(self):
        """
        Any point in the data extension `SCI` with a negative value is 
        set to NaN.
        """
        negative_values_mask = self.data < 0
        self.apply(
            lambda x: np.where(negative_values_mask, np.nan, x),
            on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )
    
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
        bad_pixels_mask = (self.dq & bad_flags) != 0
        self.apply(
            lambda data: np.where(bad_pixels_mask, np.nan, data),
            on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )

    def fill_nans(self, window_size:int = 5, repeat: bool = True):
        """
        Removes NaN values from a 2D image by applying a generic filter that replaces NaNs with the mean of surrounding pixels.
        
        Parameters
        ----------
        window_size : int, optional
            Size of the window used to compute the mean of surrounding pixels, by default 5.
        repeat : bool, optional
            If True, the process will be repeated until no NaN values remain. If False,
            it will be applied only once, by default True.
        
        Notes
        -----
        Actually, works for 3d or Nd arrays.
        """
        from .fft_utils import fill_nans_image
        self.apply(
            lambda data: fill_nans_image(data, window_size=window_size, repeat=repeat),
            on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )

    def remove_background(self):
        """Remove the background from the data, by subtracting the median of the pixels in an annulus around the star."""
        from .bkgsub_utils import remove_background
        self.apply(
            remove_background,
            on_extensions=['SCI']
        )
    
    def remove_background_poly(self, degree:int = 1):
        """
        Remove the background from the data by fitting a 2d polynomial to the pixels.
        
        Parameters
        ----------
        degree: int
            The degree of the polynomial to fit. 1 for a plane, 2 for a paraboloid, etc.
        """
        from .bkgsub_utils import remove_background_poly
        self.apply(
            lambda data: remove_background_poly(data, degree=degree),
            on_extensions=['SCI']
        )
        
    def remove_medians(self, quantile:float = 0.5):
        """
        Row-wise and column-wise removes the median (or any quantile) of the pixels in the data.
        """
        from .bkgsub_utils import remove_background_2dquantiles
        self.apply(
            lambda data: remove_background_2dquantiles(data, quantile=quantile),
            on_extensions=['SCI']
        )

    def remove_medians_rot(self, angle_deg:float = -33):
        """
        Removes the median along an oblique axis by rotating the image (with function `rotate_image`),
        computing the median along the horizontal axis, and rotating back. This is useful as some
        MIRI observations sometimes have some reflection artifacts that produces big sinusoidal
        oscillations along a diagonal axis. This function manages to remove them.
    
        Parameters
        ----------
        angle_deg : float, optional
            Angle in degrees to rotate the image for median subtraction, by default -33.
        """
        from .bkgsub_utils import remove_medians_rot
        self.apply(
            lambda data: remove_medians_rot(data, angle_deg=angle_deg),
            on_extensions=['SCI']
        )
        
    
    def apply_parity_flat(self):
        """
        Estimates the gains of different groups of pixels:
        - even row, even column
        - even row, odd column
        - odd row, even column
        - odd row, odd column

        The gain correction is applied as a flat field correction.
        The correction is very close to 1 (like 1e-3 level).
        """
        from .bkgsub_utils import apply_parity_flat
        self.apply(
            apply_parity_flat,
            on_extensions=['SCI']
        )
    
    def remove_bad_pixels(self, threshold:float = 4.0, window_size:int = 5):
        """
        Locate bad pixels in the data. Sets to NaN across all data
        extensions. Run `fill_nans()` next to fill the NaNs.

        Parameters
        ----------
        threshold: float
            The threshold in number of standard deviations to consider a
            pixel as bad.
        window_size: int
            The size of the window used to compute the mean and standard
            deviation.
        """
        from .fft_utils import remove_bad_pixels
        bad_pixels_mask = np.isnan(remove_bad_pixels(self.data, threshold=threshold, window_size=window_size))
        self.apply(
            lambda data: np.where(bad_pixels_mask, np.nan, data),
            on_extensions=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )

    def crop_to(self, shape:tuple[int, int]):
        """
        Crop the data to a given shape, centered.
        """
        from .fft_utils import crop_to
        self.apply(
            lambda data: crop_to(data, shape=shape), # apply to all
            ignore_shape=True # because the shape will change after cropping
        )
        
    def crop_empty_axes(self, treshold:float = 0.5):
        """
        While there are columns with more than `treshold` fraction of NaNs, 
        crop the data by removing one column from each side.
        Same for rows.
        """
        # 1. Crop columns first
        while True:
            col_nan_fraction:np.ndarray = np.isnan(self.data).mean(axis=0)
            if col_nan_fraction.max(initial=0) <= treshold:
                break
            # crop one column from each side
            self.apply(
                lambda data: data[:, 1:-1],
                ignore_shape=True
            )
        # 2. Then crop rows
        while True:
            row_nan_fraction:np.ndarray = np.isnan(self.data).mean(axis=1)
            
            if row_nan_fraction.max(initial=0) <= treshold:
                break
            # crop one row from each side
            self.apply(
                lambda data: data[1:-1, :],
                ignore_shape=True
            )

    def shift(self, dx:float, dy: float, no_subpix:bool = False):
        """
        Shift the data by (dx, dy) pixels.
        Positive dx shifts to the right, positive dy shifts down.

        Parameters
        ----------
        dx, dy: float
            The shift in pixels. Can be fractional.
        no_subpix: bool
            If True, only apply the integer part of the shift, and ignore the fractional part.
        """
        if not no_subpix:
            if 'DQ' in self.hdul:
                del self.hdul['DQ'] # after interpolation, data quality no longer makes sense.
        from .fft_utils import shift_image
        self.apply(
            lambda data: shift_image(data, dx=dx, dy=dy, no_subpix = no_subpix),
        )
        # update target offset
        if no_subpix:
            dx, dy = int(np.round(dx)), int(np.round(dy))
        self.target_offset = self.target_offset + np.array([dx, dy]) * self.pixel2arcsec

    def center(self, no_subpix:bool = True):
        """
        Center the star in the image using a 2D gaussian fit.
        """ 
        # assert self.ndim == 2, "Centering is only implemented for 2D images."

        if self.is_miri_coronagraphy:
            # shift by the known offset of the coronagraph center
            dx, dy = -self.target_offset / self.pixel2arcsec
            self.shift(dx, dy, no_subpix=no_subpix)
            return
        
        from .fft_utils import find_star_position
        dx, dy = find_star_position(self.data, centered = True)
        self.shift(-dx, -dy, no_subpix=no_subpix)

    def align(
        self,
        image_array2d:np.ndarray,
        no_subpix:bool = False,
        max_shift: int = None,
        auto_initialize:bool = True
    ):
        """
        Align the star in the image to the star in the provided image.

        Parameters
        ----------
        image_array2d: np.ndarray | JFits
            A 2D image to which the present image will be aligned, for optimal RDI.
        no_subpix: bool
            If True, only apply the integer part of the shift, and ignore the fractional part.
        max_shift: int
            The maximum shift in pixels to apply. If the optimal shift is larger than this, it
            is set to this value. This is useful to avoid crazy shifts due to bad data or a failed fit.
        auto_initialize: bool
            If True, the method will first try to automatically initialize the shift by aligning maximal
            pixels. This works very well for MIRI Imaging, but not coronagraphy, as it might try
            to align different blobs of the coronagraphic PSFs.
        """
        if isinstance(image_array2d, JFits):
            image_array2d = image_array2d.data

        assert self.ndim == 2, "Alignement is only implemented for 2D images."
        from .fft_utils import get_optimal_shift
        dx, dy = get_optimal_shift(image_array2d, self.data, max_shift=max_shift, auto_initialize=auto_initialize)
        self.shift(dx, dy, no_subpix=no_subpix)

    def get_rotation(self) -> float:
        """
        Finds the rotation angle in radians to align the image
        with north up, based on the WCS of the present `JFits` object.

        Returns
        -------
        rotation_angle_rad: float
            The rotation angle in radians to align the image with north up, east left.
            Apply this rotation, and switch the x axis, to convert coordinates from
            detector frame to sky frame.
        """
        # Use a reference pixel near the image center, then measure the local
        # sky direction of +North in pixel space from the WCS.
        x0 = (self.shape[1] - 1) / 2
        y0 = (self.shape[0] - 1) / 2

        sky0 = SkyCoord.from_pixel(x0, y0, self.wcs)
        sky_north = sky0.directional_offset_by(0 * u.deg, 1 * u.arcsec)
        xN, yN = sky_north.to_pixel(self.wcs)

        north_vec = np.array([xN - x0, yN - y0])

        # Angle between the measured north direction and the positive vertical axis.
        # Rotating by this angle puts north up and east left.
        rotation_angle_rad = np.arctan2(north_vec[0], north_vec[1])
        return -rotation_angle_rad

    def align2north(
        self,
        image_array2d: np.ndarray,
        rotation_angle_deg: float = None
    ) -> np.ndarray:
        """
        Rotates the image, assumed to have the same orientation as the present `JFits` object,
        (for instance residuals) to align with north up, east left, based on the WCS of the present
        `JFits` object.

        Can be an image of any dimension, only the last two dimensions will be rotated.

        Parameters
        ----------
        image_array2d: np.ndarray
            The image to rotate, assumed to have the same orientation as the present `JFits` object.
        rotation_angle_deg: float, optional
            The rotation angle in degrees to apply. If None, the rotation angle will be computed from
            the WCS of the present `JFits` object. This is implemented to allow for a custom rotation
            angle.
        """
        from scipy.ndimage import rotate

        # update target position offset to account for rotation
        self.target_offset = np.array(self.sep2radec(*self.target_offset))

        rotation_angle_deg = np.degrees(self.get_rotation()) if rotation_angle_deg is None else rotation_angle_deg
        return rotate(
            image_array2d,
            rotation_angle_deg,
            reshape=False,
            order=1,
            mode='constant',
            cval=np.nan,
            prefilter=True,
            axes=(-2, -1)
        )

    def sep2radec(self, sep_x: float, sep_y: float) -> tuple[float, float]:
        """
        Converts a separation (x, y) to a separation in RA and Dec, based on the WCS of the present `JFits` object.

        Parameters
        ----------
        sep_x: float
            The separation along the x-axis (horizontal).
        sep_y: float
            The separation along the y-axis (vertical).

        Returns
        -------
        ra_sep: float
            The separation in RA, in same units as input.
        dec_sep: float
            The separation in Dec in same units as input.
        """
        # 1. Get the rotation angle
        rotation_angle_rad = self.get_rotation()
        # 2. Rotate the separation vector by the rotation angle
        sep_rotated = np.array([sep_x, sep_y]) @ np.array([
            [np.cos(rotation_angle_rad), np.sin(rotation_angle_rad)],
            [-np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)]])
        return -sep_rotated[0], sep_rotated[1] # since ra increases to the east (left)

    def radec2sep(self, ra_sep: float, dec_sep: float) -> tuple[float, float]:
        """
        Converts a separation in RA and Dec to a separation (x, y), based on the WCS of the present `JFits` object.

        Parameters
        ----------
        ra_sep: float
            The separation in RA.
        dec_sep: float
            The separation in Dec.

        Returns
        -------
        sep_x: float
            The separation along the x-axis (horizontal).
        sep_y: float
            The separation along the y-axis (vertical).
        """
        # 1. Get the rotation angle
        rotation_angle_rad = self.get_rotation()
        # 2. Rotate the separation vector by the negative rotation angle
        sep_rotated = np.array([-ra_sep, dec_sep]) @ np.array([
            [np.cos(-rotation_angle_rad), np.sin(-rotation_angle_rad)],
            [-np.sin(-rotation_angle_rad), np.cos(-rotation_angle_rad)]])
        return sep_rotated[0], sep_rotated[1]

    # -------------------------- #
    # !-- Combine N Collapse --! #
    # -------------------------- #

    @staticmethod
    def concatenate_segments(segments:list['JFits'], int_dim:int = 0) -> 'JFits':
        """
        Concatenates multiple segments of the same observation
        into a single JFits object, by concatenating the data and
        all the extensions along the integration axis (axis 0).

        Parameters
        ----------
        segments: list of JFits
            The segments to concatenate. Must all correspond to the same observation, and be of the same
            type (uncal, rate, cal, rateints or calints).
        int_dim: int
            The dimension of the integration axis. Set to None if the integration
            dimension has already been collapsed (if you work on cals for instance).
            If so, one dimension will be added to the data for concatenation, then
            removed after concatenation by collapsing (averaging) along this dimension,
            weighted by the number of integrations in each segment.
        
        """

        # 1. Check that all segments correspond to the same observation
        assert all(seg.unique_observation_id == segments[0].unique_observation_id for seg in segments), "All segments must have the same observation id. Cannot combine them."
        assert all(seg.type == segments[0].type for seg in segments), "All segments must have the same type (uncal, rate, cal, rateints or calints). Cannot combine them."
        assert all(seg.ndim == segments[0].ndim for seg in segments), "All segments must have the same number of dimensions. Cannot combine them."
        if segments[0].ndim == 2:
            int_dim = None
        if int_dim is not None and int_dim != 0:
            raise NotImplementedError("As the number of integrations is not constant between segments, concatenating segments on something other than integration dimension (0 or None) is impossible.")

        # 2. Sort segments by their segment index
        segments = sorted(segments, key=lambda seg: seg.segment_index)
        # check that all segments are present
        expected_indices = list(range(segments[0].n_segments))
        actual_indices = [seg.segment_index for seg in segments]
        assert expected_indices == actual_indices, f"Segments are missing or duplicated. Expected segment indices: {expected_indices}, actual segment indices: {actual_indices}. Cannot combine them."

        # 3. Create the result file (a copy of the first segment)
        result = segments[0].copy()
        if int_dim is None:
            integration_counts = np.array([seg.integration_count for seg in segments])
            weights = integration_counts / np.sum(integration_counts)
        

        # 4. Concatenate the data and all the extensions along axis 0 (data might be 2, 3 or 4D).
        for ext in list(result.hdul):
            if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                continue # skip non-data extensions
            result._set_data(
                ext.name,
                np.concatenate(
                    [
                        (seg._get_data(ext.name)[None, ...] if int_dim is None else seg._get_data(ext.name))
                        for seg in segments
                    ],
                    axis=(0 if int_dim is None else int_dim)
                ),
                _ignore_shape=True
            )
        # 5. If 2D, collapse by averaging

        if int_dim is None:
            if result.ndim == 3:
                weights = weights.reshape(-1, 1, 1)
            elif result.ndim == 4:
                weights = weights.reshape(-1, 1, 1, 1)
            else:
                raise ValueError(f"Invalid number of dimensions {result.ndim} for concatenated data. Expected 2, 3 or 4.")

            for ext in list(result.hdul):
                if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                    continue # skip non-data extensions
                data = result._get_data(ext.name)
                if ext.name == 'SCI':
                    collapsed_data = np.sum(data * weights, axis=0)
                elif ext.name == "ERR":
                    var = data**2
                    collapsed_var = np.sum(var * weights**2, axis=0)
                    collapsed_data = np.sqrt(collapsed_var)
                elif ext.name == 'DQ':
                    collapsed_data = np.bitwise_or.reduce(data.astype(np.uint32), axis=0)
                elif ext.name.startswith('VAR'):
                    collapsed_data = np.sum(data * weights**2, axis=0)
                else:
                    Message(f"Deleting unknown extension; {cstr((ext.name)):r}", "!")
                    del result.hdul[ext.name]
                    collapsed_data = None
                    # these extension are unknown to JFits, drop them
                    # assume mean
                if collapsed_data is not None:
                    result._set_data(ext.name, collapsed_data, _ignore_shape=True)

        # 6. Update the header to signify that there aren't mulitple segments anymore.
        total_nints = sum([jf.integration_count for jf in segments])

        result.hdul[0].header['EXSEGTOT'] = 1
        result.hdul[0].header['EXSEGNUM'] = 1
        result.hdul[0].header['INTSTART'] = 1
        result.hdul[0].header['INTEND'] = total_nints

        return result
    

    def collapsed(
        self,
        dim: int = 0
    ) -> "JFits":
        """
        Collapses the data by averaging along the specified dimension (default is -3, the integration axis), and propagating the uncertainties accordingly.
        Does not modify the original object.

        This can only be called on 3D (ints) and 4D (int + groups) data.
        """
        self = self.copy() # avoid modifying the original object

        # 1. Check Dimensions
        if dim < 0:
            dim = self.ndim + dim
        assert 0 <= dim < self.ndim, f"Invalid dimension {dim} for data with {self.ndim} dimensions."
        
        # 2. Collapse data
        for ext in list(self.hdul):
            if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                continue # skip non-data extensions
            if ext.name == 'SCI':
                self._set_data(
                    ext.name,
                    np.nanmean(self._get_data(ext.name), axis=dim),
                    _ignore_shape=True
                )
            elif ext.name.startswith('ERR'):
                var = self._get_data(ext.name)**2
                n_data_not_nan = np.sum(~np.isnan(var), axis=dim).astype(np.float32)
                n_data_not_nan[n_data_not_nan == 0] = np.nan # avoid dividing by zero
                collapsed_var = np.nansum(var, axis=dim) / n_data_not_nan**2 # var of the mean is the sum of the vars divided by n^2
                self._set_data(
                    ext.name,
                    np.sqrt(collapsed_var),
                    _ignore_shape=True
                )
            elif ext.name.startswith('VAR'):
                var = self._get_data(ext.name)
                n_data_not_nan = np.sum(~np.isnan(var), axis=dim).astype(np.float32)
                n_data_not_nan[n_data_not_nan == 0] = np.nan # avoid dividing by zero
                collapsed_var = np.nansum(var, axis=dim) / n_data_not_nan**2
                self._set_data(
                    ext.name,
                    collapsed_var,
                    _ignore_shape=True
                )
            elif 'DQ' in ext.name:
                self._set_data(
                    ext.name,
                    np.bitwise_or.reduce(self._get_data(ext.name).astype(np.uint32), axis=dim),
                    _ignore_shape=True
                )
            else:
                # for other extensions, we don't know them => delete
                Message(f"Deleting unknown extension; {cstr((ext.name)):r}", "!")
                del self.hdul[ext.name]
        return self
    

    # ------------------------- #
    # !-- Error Propagation --! #
    # ------------------------- #

    def __add__(self, other: "JFits") -> "JFits":
        """
        Add two JFits objects together while propagating uncertainties.

        If other is not a JFits object, it is assumed to be a scalar and added to the SCI extension only.
        """

        if not isinstance(other, JFits):
            out = self.copy()
            out._set_data("SCI", self.data + other)
            return out

        assert isinstance(other, JFits), "Can only add JFits objects."
        assert self.shape == other.shape, f"Data shapes must match for addition. Got {self.shape} and {other.shape}."
        result = self.copy()

        for ext in list(result.hdul):
            if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                continue # skip non-data extensions
            if ext.name not in other.hdul:
                del result.hdul[ext.name] # if the extension is not present in the other JFits,
                # we cannot propagate it, so we remove it from the result.
            elif ext.name == "SCI":
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) + other._get_data(ext.name)
                )
            elif ext.name == "ERR":
                var1 = self._get_data(ext.name)**2
                var2 = other._get_data(ext.name)**2
                result._set_data(
                    ext.name,
                    np.sqrt(var1 + var2)
                )
            elif ext.name.startswith('VAR'):
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) + other._get_data(ext.name)
                )
            elif ext.name == 'DQ':
                result._set_data(
                    ext.name,
                    np.bitwise_or(self._get_data(ext.name).astype(np.uint32), other._get_data(ext.name).astype(np.uint32))
                )
            else:
                # for other extensions, remove them because i don't know what to do with them
                Message(f"Deleting unknown extension; {cstr((ext.name)):r}", "!")
                del result.hdul[ext.name]

        return result

    __radd__ = __add__  # support sum()

    def __mul__(self, scalar: float) -> "JFits":
        """
        Multiply JFits data by a scalar while propagating uncertainties.
        """
        if not isinstance(scalar, (int, float)):
            try:
                scalar = float(scalar)
            except Exception:
                raise TypeError(f"Cannot convert {scalar} to float for multiplication.")
        # assert isinstance(scalar, (int, float)), "Can only multiply by a scalar."
        result = self.copy()

        for ext in list(result.hdul):
            if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                continue # skip non-data extensions
            if ext.name == "SCI":
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) * scalar
                )
            elif ext.name == "ERR":
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) * abs(scalar)
                )
            elif ext.name.startswith('VAR'):
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) * (scalar ** 2)
                )
            elif ext.name == 'DQ':
                pass
            else:
                # for other extensions, we simply multiply them, but there shouldn't be any anyway
                result._set_data(
                    ext.name,
                    self._get_data(ext.name) * scalar
                )
        return result

    def __rmul__(self, scalar: float) -> "JFits":
        """
        Multiply JFits data by a scalar while propagating uncertainties.
        """
        return self.__mul__(scalar)

     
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
        #assert isinstance(scalar, (int, float)), "Can only divide by a scalar."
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
        nan_mask = np.all(np.isnan(data_stack), axis=0) # mask of pixels that are nan in all JFits
        safe_stack = np.where(np.isnan(data_stack), np.inf, data_stack) # nans are ignored this way, inf can never be min
        min_data = np.nanmin(safe_stack, axis=0)
        winner_idx = np.nanargmin(safe_stack, axis=0) # index of the JFits that has the
        # minimum value at each pixel
        min_data[nan_mask] = np.nan # put back nans where all were nans
        
        # Create result JFits
        result = jfits_list[0].copy()
        result.data = min_data

        # Propagate uncertainties
        for ext in list(result.hdul):
            if ext.name in ['PRIMARY', 'ASDF', 'AREA', 'INT_TIMES']:
                continue # skip non-data extensions
            selected = np.take_along_axis(
                np.array([jf._get_data(ext.name) for jf in jfits_list]),
                winner_idx[None, ...],
                axis=0
            )[0] # take the data from the winning JFits at each pixel
            result.hdul[ext.name].data = selected        
        return result
    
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
        out = sum(jfits_list) / len(jfits_list)
        # update exposure time to the sum of exposure times
        out.hdul[0].header['EFFEXPTM'] = np.sum([jf.hdul[0].header['EFFEXPTM'] for jf in jfits_list])
        return out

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
        out._set_data(
            'ERR',
            out._get_data('ERR') * np.sqrt(np.pi / 2)
        )
        for ext in list(out.hdul):
            if ext.name.startswith('VAR_'):
                out._set_data(
                    ext.name,
                    out._get_data(ext.name) * (np.pi / 2)
                )
                
        # replace data by median
        out.data = np.median([jf.data for jf in jfits_list], axis=0)
        # update exposure time to the sum of exposure times
        out.hdul[0].header['EFFEXPTM'] = np.sum([jf.hdul[0].header['EFFEXPTM'] for jf in jfits_list])
        return out
    
    @staticmethod
    def apply_rdi(
        image_jfits:"JFits",
        reference_jfits:"JFits",
        mask: np.ndarray = None,
        allow_intercept:bool = True
    ) -> "JFits":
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

    @staticmethod
    def apply_brdi(
        image_jfits:"JFits",
        reference_jfits:list["JFits"],
        mask: np.ndarray = None,
        flux_ratios: list=None,
        metadata:dict = {},
        loss_func: callable = lambda residuals, mask: np.nansum(residuals[mask]**2)
    ) -> "JFits":
        """
        Wrapper around `apply_rdi` function with uncertainty
        propagation.
        """
        if not isinstance(reference_jfits, list):
            reference_jfits = [reference_jfits]

        apply_brdi(image_jfits.data, [r.data for r in reference_jfits], mask=mask, flux_ratios=flux_ratios, metadata=metadata, loss_func=loss_func)
        i = metadata["index"]
        scale = metadata["scale"]
        intercept = metadata["intercept"]

        return image_jfits - (scale * reference_jfits[i] + intercept)

    @staticmethod
    def apply_mrdi(
        image_jfits:"JFits",
        reference_jfits:list["JFits"],
        mask: np.ndarray = None,
        metadata:dict = {}
    ) -> "JFits":
        """
        Wrapper around `apply_mrdi` function with uncertainty
        propagation.
        """
        if not isinstance(reference_jfits, list):
            reference_jfits = [reference_jfits]

        apply_mrdi(image_jfits.data, [r.data for r in reference_jfits], mask=mask, metadata=metadata)

        residuals = image_jfits.copy()
        for i, r in enumerate(reference_jfits):
            residuals -= metadata["coeffs"][i] * r
        residuals -= metadata["intercept"]
        return residuals

    @staticmethod
    def apply_wrdi(
        image_jfits:"JFits",
        reference_jfits:list["JFits"],
        mask: np.ndarray = None,
        gamma: float = 1.0,
        metadata:dict = {}
    ) -> "JFits":
        """
        Wrapper around `apply_wrdi` function with uncertainty
        propagation.
        """
        if not isinstance(reference_jfits, list):
            reference_jfits = [reference_jfits]

        apply_wrdi(image_jfits.data, [r.data for r in reference_jfits], mask=mask, metadata=metadata, gamma=gamma)

        residuals = image_jfits.copy()
        for i, r in enumerate(reference_jfits):
            residuals -= metadata["coeffs"][i] * r
        residuals -= metadata["intercept"]
        return residuals

    @staticmethod
    def apply_pca(
        image_jfits:"JFits",
        reference_jfits:list["JFits"],
        pca_masks:list[np.ndarray] = None,
        sharpness:float = 0,
        normalize:bool = False,
        subtract_mean:bool = True,
        metadata:dict = {}
    ):
        """
        Applies PCA-based RDI to a science image given a list of reference images.
        
        Parameters
        ----------
        image_jfits : "JFits"
            The science image to process.
        reference_jfits : list["JFits"]
            List of reference images to use for RDI.
        pca_masks : list[np.ndarray]
            One PCA subtraction will be performed per mask in this list. The masks should not intersect and their union should cover the full image.
        sharpness : float, optional
            An opimal k is found by the algorithm. If sharpness is 0, the optimal k will be used. Else, K = optimal_k * (1-sharpness) + len(S) * sharpness where S is the singular values array.
        normalize : bool, optional
            If True, the reference images will be normalized to the same flux. This is useful if your references contain several
            stars of different brightness. Otherwise, do not, this would remove a potentially important degree of freedom in the PCA.
        subtract_mean : bool, optional
            If True, the mean of the reference images will be subtracted before performing PCA.
            This helps avoiding the first PCA components from being dominated by the mean of the references.
        metadata : dict, optional
            A dictionary to store metadata about the PCA process, modified in place.
            Necessary to compute PCA throughput map.

        Notes
        -----
        Uncertainty propagation thourgh the SVD is too complicated
        and not supported. Hence, we will use the uncertainty propagation
        from `apply_mrdi` instead.
        """
        out_mrdi = JFits.apply_mrdi(image_jfits, reference_jfits) # just to get the error propagation, we will replace the data with the PCA residuals
        residual_image = apply_pca(
            image_jfits.data,
            [r.data for r in reference_jfits],
            pca_masks=pca_masks,
            sharpness=sharpness,
            normalize=normalize,
            subtract_mean=subtract_mean,
            metadata=metadata
        )
        out_mrdi._set_data("SCI", residual_image)
        return out_mrdi


        

    @staticmethod
    def rot90(jfits: "JFits", k: int = 1) -> "JFits":
        """
        Rotate the JFits data by 90 degrees k times, and rotates
        the extensions accordingly.

        Returns
        -------
        JFits
            The rotated JFits object.
        """
        result = jfits.copy()
        result.apply(
            lambda x: np.rot90(x, k=k, axes=(-2, -1)),
        )
        return result


    
    # ---------------- #
    # !-- Wrappers --! #
    # ---------------- #

    def is_target(self, name:str) -> bool:
        """
        Check wether the target name matches the given name.
        """
        if name.lower().replace("-", "").replace(" ", "").replace("_", "") in [
            self._target.lower().replace("-", "").replace(" ", "").replace("_", ""),
            self.target.lower().replace("-", "").replace(" ", "").replace("_", "")
        ]:
            return True
        return oplanet.is_star_alias(self._target, name)
    
    def stpsf(self, wfe:bool = False, _remove_coronagraphic_mask: bool = False, align_psf: bool = True) -> np.ndarray:
        """
        Returns a synthetic PSF for the observation, at the correct position.
    
        Parameters
        ----------
        wfe: bool
            If True, returns a PSF generated from wavefront errors
            loaded at the date of the observation. If False, returns
            a PSF with default wavefront errors. Default is False.
        _remove_coronagraphic_mask: bool
            If True, removes the coronagraphic mask from the PSF. Default is False.
            Useful for coronagraphic data.
        align_psf: bool
            If True, aligns the PSF to the data. Otherwise, returns a centered PSF.
        """
        assert self.ndim == 2, "PSF generation is only implemented for 2D images."
        from .psf_utils import get_psf, crop_to, get_psf_nrc
        date = self.observation_date if wfe else None

        if hasattr(self, "_cached_psf") and wfe:
            psf = self._cached_psf
        else:
            if self.ismiri:
                psf = get_psf(
                    self.filter,
                    oversample=4 if self.is_miri_coronagraphy else 1, # for coronagraphy, we need a higher oversampling to get the center right
                    downsample_factor=4 if self.is_miri_coronagraphy else 1,
                    date = date,
                    _remove_coronagraphic_mask=_remove_coronagraphic_mask
                )
            else:
                psf = get_psf_nrc(
                    self.filter,
                    self.detector,
                    self.instrument_configuration["coronagraphic_mask"].upper(),
                    self.instrument_configuration["pupil"].upper(),
                    oversample=4 if self.is_nircam_coronagraphy else 1,
                    downsample_factor=4 if self.is_nircam_coronagraphy else 1,
                    date = date,
                    _remove_coronagraphic_mask=_remove_coronagraphic_mask
                )
            if wfe:
                # self._cached_psf = psf # never cache, too dangerous
                pass

        # crop to image size
        shape = self.data.shape[-2:]
        psf = crop_to(psf, shape=shape)
        # align
        if align_psf:
            if self.ndim == 2:
                if not self.is_miri_coronagraphy and not self.is_nircam_coronagraphy:
                    from .fft_utils import align_image
                    psf = align_image(psf, self.data)
                else:
                    from .fft_utils import get_optimal_shift, shift_image
                    dx, dy = get_optimal_shift(self.data, psf, auto_initialize=False)
                    psf = shift_image(psf, dx=dx, dy=dy)
        return psf


    def kernel(self) -> np.ndarray:
        """
        Returns a PSF kernel of uneven shape to use for convolution.
        """
        if hasattr(self, "_cached_kernel"):
            return self._cached_kernel

        if self.ismiri:
            from .psf_utils import get_psf
            self._cached_kernel = get_psf(
                self.filter,
                oversample=4 if self.is_miri_coronagraphy else 1, # for coronagraphy, we need a higher oversampling to get the center right
                downsample_factor=4 if self.is_miri_coronagraphy else 1,
                _remove_coronagraphic_mask=True,
                fov_pixels=183
            )
        else:
            from .psf_utils import get_psf_nrc
            self._cached_kernel = get_psf_nrc(
                self.filter,
                self.detector,
                self.instrument_configuration["coronagraphic_mask"].upper(),
                self.instrument_configuration["pupil"].upper(),
                oversample=4 if self.is_nircam_coronagraphy else 1,
                downsample_factor=4 if self.is_nircam_coronagraphy else 1,
                _remove_coronagraphic_mask=True,
                fov_pixels=253
            )
        return self._cached_kernel


    # ----------------------- #
    # !-- Context Manager --! #
    # ----------------------- #

    def psfsub(_self, wfe:bool = False):
        """
        Returns a context manager that subtracts a synthetic PSF from the data when entering,
        and adds it back when exiting, so that the original data is not modified outside of
        the context. This can be useful to perform operations that might be biased by the 
        presence of the star as the center, such as finding bad pixel.

        Parameters
        ----------
        wfe: bool
            If True, uses a PSF generated from wavefront errors loaded at the date of the observation.
            If False, uses a PSF with default wavefront errors. Default is False. Probably not very
            useful to include wavefront errors here.
        """

        class PSFSubContext:
            def __init__(self, jfits: "JFits"):
                self.jfits = jfits
                self.psf = None
            
            def __enter__(self):
                from .psf_utils import get_psf
                from .fft_utils import apply_rdi, fill_nans_image, get_rdi_params

                psf = self.jfits.stpsf(wfe=wfe)
                a, b = get_rdi_params(self.jfits.data, psf, allow_intercept=True)
                subtracted_psf = a * psf #+ b
                self.jfits._temp_subtracted_psf = subtracted_psf # i don't like it very much...
                
                self.jfits.data -= self.jfits._temp_subtracted_psf # subtract the PSF from the data
                return self.jfits
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                self.jfits.data += self.jfits._temp_subtracted_psf
                self.jfits._temp_subtracted_psf = None # remove the temporary attribute

        return PSFSubContext(_self)

    def bkgsub(_self):
        """
        Returns a context manager that subtracts the background from the data when entering,
        and adds it back when exiting, so that the original data is not modified outside of
        the context.
        """
        class BkgSubContext:
            def __init__(self, jfits: "JFits"):
                self.jfits = jfits
                self.background = None
            
            def __enter__(self):
                from .bkgsub_utils import remove_background
                self.background = remove_background(self.jfits.data)
                self.jfits.data -= self.background
                return self.jfits
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                self.jfits.data += self.background
        return BkgSubContext(_self)
    
    def measure_flux(self) -> float:
        """
        Measures the flux of the star in the image by fitting a PSF
        to the data. Not available for coronagraphic data.
        """
        assert not self.is_miri_coronagraphy, "Flux measurement is not implemented for coronagraphic data."
        with self.psfsub(wfe=False):
            flux = np.sum(self._temp_subtracted_psf) / np.sum(self.stpsf(wfe=False))
        return flux

    # ------------------ #
    # !-- Simulation --! #
    # ------------------ #
    
    def sim(
        self,
        psf:bool = True,
        wfe: bool = False,
        noise: bool = True,
        background: bool = True
    ) -> "JFits":
        """
        Returns a simulated version of the `JFits` object, by replacing the data with a synthetic PSF
        with flux correponding to the remeasured flux in the image, background level corresponding
        to the measured background level in the image, and adding gaussian noise corresponding to 
        the noise level present in the `ERR` extension of the `JFits` object.

        Parameters
        ----------
        psf: bool
            If True, put's a scaled, aligned PSF in the image. If False, only adds gaussian noise.
            Put to False if you generate simulated data from PSF subtracted images.
        wfe: bool
            If True, uses a PSF generated from wavefront errors loaded at the date of the
            observation. If False, uses a PSF with default wavefront errors. Default is False.
        noise: bool
            If True, adds gaussian noise to the image. If False, no noise is added.
        background: bool
            If True, adds background level to the image. If False, no background is added.
        """
        # 1. Estimate the background level
        if not background:
            background_level = 0
        else:
            from .bkgsub_utils import remove_background
            background_level = np.nanmedian(self.data - remove_background(self.data))

        if psf:
            # 2. Measure the flux of the star
            flux = self.measure_flux()
            
            # 3. Get the synthetic PSF
            psf = self.stpsf(wfe)
        else:
            psf = np.zeros(self.data.shape[-2:]) # no PSF, just noise and background
            flux = 0.0

        # 4. Duplicate the PSF along any additional dimensions of the data (for instance if the data is 3D or 4D)
        while psf.ndim < self.data.ndim:
            psf = psf[None, ...]
        
        # 4. Get the photon noise
        if noise:
            noisy_data = np.random.normal(loc=0, scale=self.error)
            noisy_data[np.isnan(noisy_data)] = 0 # replace nans by zeros
        else:
            noisy_data = 0
        
        # 5. Create the simulated data
        simulated_data = flux * psf + background_level + noisy_data
        
        # 6. Return the JFits object
        jf = self.copy()
        jf.data = simulated_data
        jf._set_data('ERR', np.where(~np.isnan(self.error), self.error, 0)) # keep the same error extension
        return jf
    
    @staticmethod
    def etc(
        star_name:str,
        date:str|int,
        filter:str,
        exposure_time:float
    ) -> np.ndarray:
        """
        Returns a simulated JWST observation with scaled PSF and background level.
        Counts the expected number of photons corresponding to this flux and this
        exposure time. Deduce the random noise to apply to the image.
        """
        # 1. Get the synthetic PSF
        from .psf_utils import get_psf
        psf = get_psf(filter)
        
        # 2. Get the flux of the star
        from oplanet import get_photometry_jy
        flux_jy = get_photometry_jy(star_name, filter)
        
        # 3. Get background level
        from .bkgsub_utils import get_jwst_background, get_photon_noise
        background_level = get_jwst_background(star_name, date, filter)
        
        # 4. Simulate the full, noiseless image
        image = flux_jy * psf + background_level
        
        # 5. Get the photon noise
        noise = get_photon_noise(image, filter, exposure_time)
        
        # 6. Add noise to the image
        noisy_image = image + np.random.poisson(noise)
        
        return noisy_image
    
    def shorten_exposure_time(self, factor: float):
        """
        Multiplies the exposure time of the observation by a given factor (by adding random noise
        in the image) and scales the error accordingly.
        """
        assert 0 < factor <= 1, "Factor must be between 0 and 1."

        # 1. How much noise should be added to the image?
        additional_noise = self.error * np.sqrt(1/factor - 1)
        new_image = self.data + np.random.normal(loc=0, scale=additional_noise)

        # 2. Replace the data and error in the JFits object
        self.data = new_image
        self._set_data(
            'ERR',
            self.error * np.sqrt(1/factor)
        )
        self.hdul[0].header['EFFEXPTM'] = float(self.hdul[0].header['EFFEXPTM']) * factor
        self.hdul[0].header['EFFINTTM'] = float(self.hdul[0].header['EFFINTTM']) * factor
        self.hdul[0].header['TGROUP'] = float(self.hdul[0].header['TGROUP']) * factor

    def inject(
        self, flux,
        x: float = None,
        y: float = None,
        r: float = None,
        theta_deg: float = None
    ) -> None:
        """
        Injects a point source at the given separation.

        Parameters
        ----------
        flux : float
            The flux of the point source in the same units as the data.
        x : float, optional
            The x-coordinate of the point source in pixels. If not provided, must provide r and theta.
        y : float, optional
            The y-coordinate of the point source in pixels. If not provided, must provide r and theta.
        r : float, optional
            The radial separation of the point source from the center in arcseconds. If not provided, must provide x and y.
        theta_deg : float, optional
            The position angle of the point source in degrees. If not provided, must provide x and y.
            In the current rotated frame, not in the frame where North points up.
        
        Notes
        -----
        This method modifies the data in place. It does not return a new JFits object.
        It also assumes that the star is centered in the image.

        The injected PSF is generated in the absence of a coronagraphic mask (so that the psf
        itself is independant of the position). With a coronagraph, this is only accurate
        far from the mask (at large separations).
        """
        psf = self.stpsf(wfe=False, _remove_coronagraphic_mask=True)
        
        if x is not None:
            assert y is not None, "If x is provided, y must also be provided."
            assert r is None and theta_deg is None, "If x and y are provided, r and theta must not be provided."
        elif r is not None:
            assert theta_deg is not None, "If r is provided, theta must also be provided."
            x_pix = r / self.pixel2arcsec * np.cos(np.radians(theta_deg))
            y_pix = r / self.pixel2arcsec * np.sin(np.radians(theta_deg))
        else:
            raise ValueError("Either x and y or r and theta must be provided.")
        if r is not None:
            x = r * np.cos(np.radians(theta_deg))
            y = r * np.sin(np.radians(theta_deg))

        x_pix = x / self.pixel2arcsec
        y_pix = y / self.pixel2arcsec

        from .fft_utils import shift_image
        shifted_psf = shift_image(psf, dx=x_pix, dy=y_pix)
        self.data += flux * shifted_psf
        



    # -------------- #
    # !-- Pickle --! #
    # -------------- #

    def __getstate__(self):
        state = self.__dict__.copy()
        hdul = state["hdul"]
        buffer = io.BytesIO()
        hdul.writeto(buffer)
        state["hdul"] = buffer.getvalue()
        return state

    def __setstate__(self, state):
        hdul_bytes = state["hdul"]
        state["hdul"] = fits.open(
            io.BytesIO(hdul_bytes),
            memmap=False,
        )
        self.__dict__.update(state)
    

    # ---------- #
    # !-- IO --! #
    # ---------- #

    def nice_filename(self, suffix:str = None) -> str:
        """
        Returns a nice filename for the fits file, so that it becomes more
        readable and easier to query.

        Parameters
        ----------
        suffix : str, optional
            A suffix to add to the filename. If None, uses the type of the file (e.g., "uncal", "rate", "cal", etc.). Default is None.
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
        suffix = f"{self.type}.fits" if suffix is None else suffix.replace(".fits", "") + ".fits"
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
    
    def save(self, filepath:str):
        """
        Saves the fits file to the given filepath.
        """
        self.hdul.writeto(filepath, overwrite=True)
        
    def reset(self):
        """
        Reset the data to the original data, before any modification.
        This basically reloeds the file.
        """
        self.hdul.close()
        self.__init__(self._filepath, self._memmap)
        
    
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
        info["target"] = info["target"].upper().replace("OFFSET", "").replace("BACKGROUND","").replace("BKG","").strip()
        return info
    
    #@check_paths("MIRIX_RDI", check_existence=False)
    @staticmethod
    def find_files(
        folders:str | list[str] | None = None,
        targets:str | list[str] | None = None,
        filters:str | list[str] | None = None,
        pids:int | list[int] | None = None,
        observation_numbers:int | list[int] | None = None,
        subarrays:str | list[str] | None = None,
        dates:str | list[str] | None = None,
        types:Literal["uncal", "rate", "cal", "rateints", "calints", "grp", "ramp"] | list[Literal["uncal", "rate", "cal", "rateints", "calints", "grp", "ramp"]] | None = None,
        include_subfolders:bool = True,
        reject_substrings:str | list[str] | None = ["background", "bkg", "offset"],
        select_substrings:str | list[str] | None = None
    ):
        """
        Finds all matching files in the given folders, and returns a list of their paths.

        Parameters
        ----------
        folders : str or list of str, optional
            The folder(s) to search for files. If None, uses the MIRIX_RDI environment variable or defaults to ~/.mirix/rdi_data.
        targets : str or list of str, optional
            The target(s) to search for. If None, all targets are included.
        filters : str or list of str, optional
            The filter(s) to search for. If None, all filters are included.
        pids : int or list of int, optional
            The program ID(s) to search for. If None, all program IDs are included.
        observation_numbers : int or list of int, optional
            The observation number(s) to search for. If None, all observation numbers are included.
        subarrays : str or list of str, optional
            The subarray(s) to search for. If None, all subarrays are included.
        dates : str or list of str, optional
            The date(s) to search for. If None, all dates are included. Format is YYYY-MM-DD.
        types : str or list of str, optional
            The type(s) of files to search for. If None, all types are included.
        include_subfolders : bool, optional
            Whether to include subfolders in the search. Default is True.
        reject_substrings : str or list of str, optional
            Substrings to reject in the target names. If None, no substrings are rejected. Default is ["background", "bkg", "offset"].
            This allows to avoid including background observations in the search.
        select_substrings : str or list of str, optional
            Substrings to select in the target names. If None, no substrings are selected. This allows to specifically select
            background observations if needed, for instance by setting select_substrings=["background", "bkg", "offset"],
            which triggers if ANY of the substrings is present in the taget name.
        
        Notes
        -----
        An empty list will effectively discard all files. On the other hand, if a parameter is set to None, it won't look at
        that parameter at all.
        """
        if folders is None:
            mirix_folder = os.environ.get("MIRIX", os.path.expanduser("~/.mirix"))
            folders = os.environ.get("MIRIX_RDI", os.path.join(mirix_folder, "rdi_data"))

        # 1. Transform all inputs into lists
        if isinstance(folders, str):
            folders = [folders]
        assert all(isinstance(f, str) for f in folders), f"Folders must be strings, got [{', '.join([str(type(f)) for f in folders])}]."
        assert all(os.path.exists(f) for f in folders), "All folders must exist."

        if isinstance(targets, str):
            targets = [targets]
        elif targets is None:
            pass
        elif isinstance(targets, list):
            assert all(isinstance(t, str) for t in targets), f"Targets must be strings, got [{', '.join([str(type(t)) for t in targets])}]."
        else:
            raise ValueError(f"Targets must be a string or a list of strings, got {type(targets)}.")

        if isinstance(filters, str):
            filters = [filters]
        elif filters is None:
            pass
        elif isinstance(filters, list):
            assert all(isinstance(f, str) for f in filters), f"Filters must be strings, got [{', '.join([str(type(f)) for f in filters])}]."
        else:
            raise ValueError(f"Filters must be a string or a list of strings, got {type(filters)}.")
        
        if isinstance(pids, int):
            pids = [pids]
        elif pids is None:
            pass
        elif isinstance(pids, list):
            assert all(isinstance(p, int) for p in pids), f"PIDs must be integers, got [{', '.join([str(type(p)) for p in pids])}]."
        else:
            raise ValueError(f"PIDs must be an integer or a list of integers, got {type(pids)}.")
        
        if isinstance(observation_numbers, int):
            observation_numbers = [observation_numbers]
        elif observation_numbers is None:
            pass
        elif isinstance(observation_numbers, list):
            assert all(isinstance(o, int) for o in observation_numbers), f"Observation numbers must be integers, got [{', '.join([str(type(o)) for o in observation_numbers])}]."
        else:
            raise ValueError(f"Observation numbers must be an integer or a list of integers, got {type(observation_numbers)}.")
        
        if isinstance(subarrays, str):
            subarrays = [subarrays]
        elif subarrays is None:
            pass
        elif isinstance(subarrays, list):
            assert all(isinstance(s, str) for s in subarrays), f"Subarrays must be strings, got [{', '.join([str(type(s)) for s in subarrays])}]."
        else:
            raise ValueError(f"Subarrays must be a string or a list of strings, got {type(subarrays)}.")
        
        if isinstance(dates, str):
            dates = [dates]
        elif dates is None:
            pass
        elif isinstance(dates, list):
            assert all(isinstance(d, str) for d in dates), f"Dates must be strings, got [{', '.join([str(type(d)) for d in dates])}]."
        else:
            raise ValueError(f"Dates must be a string or a list of strings, got {type(dates)}.")
        
        if isinstance(types, str):
            types = [types]
        elif types is None:
            pass
        elif isinstance(types, list):
            assert all(isinstance(t, str) for t in types), f"Types must be strings, got [{', '.join([str(type(t)) for t in types])}]."
        else:
            raise ValueError(f"Types must be a string or a list of strings, got {type(types)}.")
        
        if isinstance(reject_substrings, str):
            reject_substrings = [reject_substrings]
        elif reject_substrings is None:
            reject_substrings = []
        elif isinstance(reject_substrings, list):
            assert all(isinstance(r, str) for r in reject_substrings), f"Reject substrings must be strings, got [{', '.join([str(type(r)) for r in reject_substrings])}]."
        else:
            raise ValueError(f"Reject substrings must be a string or a list of strings, got {type(reject_substrings)}.")

        if isinstance(select_substrings, str):
            select_substrings = [select_substrings]
        elif select_substrings is None:
            pass
        elif isinstance(select_substrings, list):
            assert all(isinstance(s, str) for s in select_substrings), f"Select substrings must be strings, got [{', '.join([str(type(s)) for s in select_substrings])}]."
        else:
            raise ValueError(f"Select substrings must be a string or a list of strings, got {type(select_substrings)}.")

        # 2. Find all files in the folders
        with Task("Loacating files..."):
            all_files: list[str] = []
            for folder in folders:
                if include_subfolders:
                    all_files += [str(f) for f in Path(folder).rglob("*.fits")]
                else:
                    all_files += [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".fits")]
            # remove duplicates without distrubing the order
            #all_files = list(set(all_files))
            all_files = list(dict.fromkeys(all_files))

        # 3. Find aliases for the targets
        if targets is not None:
            all_targets = []
            for target in targets:
                all_targets.append(target)
                all_targets.extend(oplanet.get_star_aliases(target))
            all_targets = [t.lower().replace(" ", "").replace("_", "").replace("-", "").replace("*","").strip() for t in all_targets]
            targets = list(set(all_targets)) # remove duplicates

        with Task("Locating files based on file names..."):
            
            # 4. Filter files based on types
            if types is not None:
                all_files = [f for f in all_files if any(f.endswith(f"{t}.fits") for t in types) and os.path.basename(f).startswith("jw")]
            else:
                all_files = [f for f in all_files if os.path.basename(f).startswith("jw")]

            # 5. Filter based on filename
            if filters is not None:
                all_files = [
                    f for f in all_files
                    if any(f"filter-{filter.lower()}" in os.path.basename(f).lower() for filter in filters)
                    or not "filter-" in os.path.basename(f).lower()
                ]
            if pids is not None:
                all_files = [
                    f for f in all_files
                    if any(f"pid-{pid}" in os.path.basename(f).lower() for pid in pids)
                    or not "pid-" in os.path.basename(f).lower()
                ]
            if observation_numbers is not None:
                all_files = [
                    f for f in all_files
                    if any(f"obs-{obs}" in os.path.basename(f).lower() for obs in observation_numbers)
                    or not "obs-" in os.path.basename(f).lower()
                ]
            if dates is not None:
                all_files = [
                    f for f in all_files
                    if any(f"date-{date}" in os.path.basename(f).lower() for date in dates)
                    or not "date-" in os.path.basename(f).lower()
                ]
            

        # 6. Filter files based on the other criteria
        matching_files = []
        with Task("Filtering based on file data..."):
            for filepath in ProgressBar(all_files):
                try:
                    jf = JFits(filepath, memmap=True) # don't open data, keep it fast
                except Exception as e:
                    continue # skip files that cannot be opened
                if pids is not None and jf.pid not in pids:
                    continue
                if targets is not None and not (
                    jf.target.lower().replace(" ", "").replace("_","").replace("-","").replace("*","").strip() in targets \
                        or \
                        jf._target.lower().replace(" ", "").replace("_","").replace("-","").replace("*","").strip() in targets
                ):
                    continue
                if reject_substrings is not None and any(substring.lower() in jf.target.lower() for substring in reject_substrings):
                    continue
                if select_substrings is not None and not any(substring.lower() in jf.target.lower() for substring in select_substrings):
                    continue
                if filters is not None and jf.filter.lower() not in [f.lower() for f in filters]:
                    continue
                if observation_numbers is not None and jf.observation_number not in observation_numbers:
                    continue
                if subarrays is not None and jf.subarray.lower() not in [s.lower() for s in subarrays]:
                    continue
                if dates is not None and jf.observation_date not in dates:
                    continue
                matching_files.append(filepath)

        return matching_files





    # ----------- #
    # !--Plot --! #
    # ----------- #

    def plot(
        self,
        qmin:float = 0.001,
        qmax:float = None,
        vmin:float = None,
        vmax:float = None,
        log_scale:bool = None,
        colormap:Literal['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'hsv', 'bwr'] = 'cividis',
        colorbar_shrink:float = 1.0,
        symmetric_colorbar:bool = False
    ):
        """
        Plots on the current ax the value of the data array
        (only available for 2d data).

        Parameters
        ----------
        qmin: float, optional
            Minimum quantile to use for setting the colorbar range. Only used if vmin is not set. If qmax is not set, it will be set to 1 - qmin.
            Defaults to 0.001.
        qmax: float, optional
            Maximum quantile to use for setting the colorbar range. Only used if vmax is not set. If qmin is not set, it will be set to 1 - qmax.
            Defaults to None.
        vmin: float, optional
            Minimum value to use for the colorbar. If not set, it will be set based on the qmin quantile.
            Defaults to None.
        vmax: float, optional
            Maximum value to use for the colorbar. If not set, it will be set based on the qmax quantile.
            Defaults to None.
        log_scale: bool, optional
            Whether to use a logarithmic scale for the colorbar. If not set, it will be set to True if the ratio between vmax and vmin is greater than 1e3,
            and False otherwise.
            Defaults to None.
        colormap: str, optional
            Colormap to use for the plot. Defaults to 'cividis'. Use 'hsv' for phase maps. Use 'bwr' for difference maps.
        colorbar_shrink: float, optional
            Shrink factor for the colorbar. Defaults to 1.0 (no shrink).
        """
        assert self.ndim == 2, "Plotting is only available for 2D data."
        rgrid = RGrid.from_image(self.shape, pixel2arcsec=self.pixel2arcsec)
        import matplotlib.pyplot as plt
        has_active_plots = bool(plt.get_fignums())
        if not has_active_plots:
            plt.figure(figsize=(6, 4))
            plt.title(f"{self.target} - {self.filter}")
        rgrid.plot(
            self.data,
            colorbar_label=f"Flux [{self.unit}]",
            qmin=qmin,
            qmax=qmax,
            vmin=vmin,
            vmax=vmax,  
            log_scale=log_scale,
            colormap=colormap,
            colorbar_shrink=colorbar_shrink,
            symmetric_colorbar=symmetric_colorbar
        )
        if not has_active_plots:
            plt.show()
        
    def plot_north_east(
        self,
        color="black",
        relative_arrow_size:float = 0.1,
        relative_text_margin:float = 0.15
    ):
        """
        Assumes a plot created with `plot_image2d` and adds north/east arrows to it.

        Parameters
        ----------
        color : str, optional
            Color of the arrows and text, by default "black".
        relative_arrow_size : float, optional
            Size of the arrows relative to the minimum axis size, by default 0.1.
        relative_text_margin : float, optional
            Margin from the tip of the arrows to place the text, by default 0.15.
        """
        RGrid.plot_north_east(self.wcs, color=color, relative_arrow_size=relative_arrow_size, relative_text_margin=relative_text_margin)
        

    # ---------------------------- #
    # !-- Data Reduction Steps --! #
    # ---------------------------- #

    def add_step(self, name:str, data:np.ndarray, header:dict = {}):
        """
        Adds a single data reduction step (or any data) to the HDU list.

        Notes
        -----
        This function should onl be called at the very end, once all the preprocessing has been applied.
        Otherwise, functions applied on multiple HDULs at once (like uncertainty propagation)
        might fail.
        """
        if name in self.hdul:
            # remove the existing extension if it already exists
            del self.hdul[name] 
        if data is not None:
            hdu = fits.ImageHDU(data=data, name=name)
            for key, value in header.items():
                hdu.header[key.upper()] = value
            self.hdul.append(hdu)


    def record_changes(
        self,
        name: str,
        header: dict = {}
    ):
        """
        Creates a context manager that records the initial data
        of the `JFits` objects, and when exiting the context,
        measures the difference between initial and final data.

        Parameters
        ----------
        name : str
            Name for the extension that will be created to store
            the difference between initial and final data.
            For instance, `"SUB_PSF"` or `"SUB_BKG"`.
        header : dict, optional
            Any header that you wish to include in the new extension.
            Should be provided as `{key: value}` pairs, where `key` is a
            string of 8 characters or less, and `value` is a string, int,
            float, or bool.
        
        Notes
        -----
        If the extension already exists, the changes are accumulated
        (i.e. added). Make sure that the shapes are valid.
        """

        class RCContext:
            """
            Context manager that records and change to the data.
            """
            def __init__(self, jfits: "JFits", name: str, header: dict):
                self.jfits = jfits
                self.initial_data = jfits.data.copy()
                self.name = name
                self.header = header

            def __enter__(self):
                pass

            def __exit__(self, exc_type, exc_val, exc_tb):
                # 1. Measure the difference between initial and final data
                diff = self.jfits.data - self.initial_data

                # 2. Add to the HDUL if it deosn't exist yet.
                if self.name not in self.jfits.hdul:
                    hdu = fits.ImageHDU(data=diff, name=self.name)
                    for key, value in self.header.items():
                        hdu.header[key.upper()] = value
                    self.jfits.hdul.append(hdu)
                else:
                    # 3. If it already exists, add the difference to the existing data
                    # and update the header with the new values.
                    self.jfits.hdul[self.name].data += diff
                    for key, value in self.header.items():
                        self.jfits.hdul[self.name].header[key.upper()] = value

        return RCContext(self, name, header)

    
    def analyse(
        self,
        # 1. Detlim stuff
        correct_snr: bool = True,
        detlim_nsigmas: float = 5.0,
        npix_per_element: int = 1,
        transmission_map: np.ndarray = None,
        # 2. Inversion stuff
        align2north: bool = True,
        distance_pc = None,
        inv_model: str = "hades,bhac,atmo,sonora",
        age_myr: float = None,
        metallicity: float = 0,
        # 3. Curves
        completeness = [0.50, 0.75, 0.90],
        # 4. Header Stuff
        stellar_flux_jy: float = None,
        bkg_level_jy: float = 0,
        # 5. Saving
        save_to: str = None
    ):
        """
        At the end of the data reduction, once residuals
        have been computed, following steps are typically
        always the same (measure SNR, measure fluxes,
        invert to masses and temperatures, make plots,
        add results to the HDU list, etc.).

        This function takes care of all of that, and modifies
        the `JFits` object in place.

        Parameters
        ----------
        correct_snr : bool, optional
            Whether to correct the SNR to make sure that it is gaussian. Defaults to True.
        detlim_nsigmas : float, optional
            The number of sigmas to use for the detection limit. Defaults to 5.0.
        npix_per_element : int, optional
            The number of pixels per resolution element. Defaults to 1. Use more if within an
            aperture the effective number of pixels is different (for instance 2 if the image is symmetric).
        transmission_map : np.ndarray, optional
            The transmission map to use for the flux and detection limit correction. Defaults to None (no correction).
            Use with the coronagraph.
        align2north : bool, optional
            Whether to align the resulting images to North when plotting and saving them. Defaults to True.
            Only the new extensions (SNR, FLUX, DETLIM...) will be aligned, the original data will not be modified.
        distance_pc : float, optional
            The distance to the object in parsecs. Defaults to None (retrieved automatically).
        inv_model : str, optional
            The inversion model to use. Defaults to "hades".
        age_myr : float, optional
            The age of the object in million years. Defaults to None (retrieved automatically from the Exoplanet Archive, prompted
            if not found).
        metallicity : float, optional
            The metallicity of the object (in solar dex). Defaults to 0 (solar metallicity).
        completeness : list of float, optional
            The completeness levels to use for the detection limit curves. Defaults to [0.50, 0.75, 0.90].
        stellar_flux_jy : float, optional
            The stellar flux in Jy. If not provided, it will be retrieved automatically from Vizier, but you should prefer
            on sky measurements if available.
        bkg_level_jy : float, optional
            The background level in Jy. If not provided, it will be set to 0.
        save_to : str, optional
            If provided, saves the resulting `JFits` object to the given path.
            If the path is a folder, the filename is automatically chosen.

        Notes
        -----
        Should anly be used on final residuals!

        In order to vizualize the results, you can use the `plot()` method of the `JFits` object.
        """
        jf_residuals = self
        jf_residuals.toJy()

        from .snr_utils_old import get_snr, get_snr_correction, get_corrected_snr
        from .snr_utils_old import get_flux, get_detlim_map, get_small_sample_correction_map, get_radial_profile, get_detlim_curve
        from .fft_utils import shift_image

        # 0. Parse inputs
        if transmission_map is None:
            transmission_map = np.ones(jf_residuals.data.shape[-2:])
        assert transmission_map.shape == jf_residuals.data.shape[-2:], f"Transmission map must have the same shape as the data. Got {transmission_map.shape} and {jf_residuals.data.shape[-2:]}."

        if distance_pc is None:
            try:
                distance_pc = get_distance_pc(jf_residuals.target)
            except Exception as e:
                Message(f"Unable to retrieve the distance for {jf_residuals.target}: {e}", "!")
                distance_pc = Message("Please provide the distance [pc]:").input(parser=float)
            
        if age_myr is None:
            try:
                star = NSystem(jf_residuals.target).star
                age_myr, *_ = star.age_myr
                assert age_myr is not None, f"Age not available in the Exoplanet Archive."
            except Exception as e:
                Message(f"Unable to retrieve the age for {jf_residuals.target}: {e}", "!")
                age_myr = Message("Please provide the age [Myr]:").input(parser=float)

        Message("Inversion parameters:").list({
            "Distance [pc]": distance_pc,
            "Age [Myr]": age_myr,
            "Metallicity [dex]": metallicity,
            "Inversion model": inv_model
        })
        kernel = self.kernel()

        # 1. Compute SNR
        with Task("Computing SNR..."):
            snr_map = get_snr(jf_residuals.data, kernel)
            target_mask = get_corrected_snr(snr_map) > 5
            # avoid being biased by sources...
            snr_map = get_snr(jf_residuals.data, kernel, target_mask=target_mask)
            if correct_snr:
                scale, offset = get_snr_correction(snr_map)
                snr_map_corr = (snr_map + offset) / scale
            else:
                snr_map_corr = snr_map
                scale = 1.0
                offset = 0.0

        # 2. Compute flux
        with Task("Measuring fluxes..."):
            flux_map, *_ = get_flux(
                jf_residuals.data, kernel,
                snr_map = snr_map_corr,
                scale = scale
            )

        # 3. Get 5 sigma detection limits
        with Task("Computing detection limits..."):
            detlim_map = get_detlim_map(
                jf_residuals.data,
                kernel,
                snr_map = snr_map_corr,
                scale = scale,
                n_sigmas = detlim_nsigmas
            )

            # 4. Include small sample statistics
            sss_map = get_small_sample_correction_map(
                jf_residuals.data, N_sigmas=detlim_nsigmas, npix_per_element=npix_per_element
            )
            detlim_map_raw = detlim_map.copy()
            detlim_map *= sss_map

            # 5. Rescale by misalignement attenuation
            #missalignment_attenuation = np.sum(kernel*kernel) / np.sum(kernel * shift_image(kernel, 0.5, 0.5)) # > 1
            #detlim_map *= missalignment_attenuation

            # 6. Rescale based on transmission map
            flux_map_corrected = flux_map / transmission_map
            detlim_map_corrected = detlim_map / transmission_map

        with Task("Inverting with evolutionnary grid..."):
            # 7. Invert to masses and temperatures
            einv_mass = EInversion(
                model=inv_model,
                scheme=f"{jf_residuals.filter_id},a,z->m"
            )
            einv_temp = EInversion(
                model=inv_model,
                scheme=f"{jf_residuals.filter_id},a,z->t"
            )

            mass_map, mass_map_upper, mass_map_lower = einv_mass(flux_map_corrected, age_myr, metallicity, distance_pc=distance_pc)
            mass_map, mass_map_upper, mass_map_lower = einv_mass.sort(mass_map, mass_map_upper, mass_map_lower, flux_map_corrected)

            detlim_mass_map, detlim_mass_map_upper, detlim_mass_map_lower = einv_mass(detlim_map_corrected, age_myr, metallicity, distance_pc=distance_pc)
            detlim_mass_map, detlim_mass_map_upper, detlim_mass_map_lower = einv_mass.sort(detlim_mass_map, detlim_mass_map_upper, detlim_mass_map_lower, detlim_map_corrected)

            temp_map, temp_map_upper, temp_map_lower = einv_temp(flux_map_corrected, age_myr, metallicity, distance_pc=distance_pc)
            temp_map, temp_map_upper, temp_map_lower = einv_temp.sort(temp_map, temp_map_upper, temp_map_lower, flux_map_corrected)
            detlim_temp_map, detlim_temp_map_upper, detlim_temp_map_lower = einv_temp(detlim_map_corrected, age_myr, metallicity, distance_pc=distance_pc)
            detlim_temp_map, detlim_temp_map_upper, detlim_temp_map_lower = einv_temp.sort(detlim_temp_map, detlim_temp_map_upper, detlim_temp_map_lower, detlim_map_corrected)

        # 8. Collect stellar flux if necessary
        flux_is_from_vizier = False
        if stellar_flux_jy is None:
            with Task("Retrieving stellar flux from Vizier..."):
                try:
                    stellar_flux_jy = get_photometry_jy(self._target, self.filter)
                    flux_is_from_vizier = True
                except Exception as e:
                    Message(f"Unable to retrieve the stellar flux for {self._target} in {self.filter}: {e}", "!")
                    stellar_flux_jy = np.nan
        self.hdul[0].header["STFLUXJY"] = stellar_flux_jy
        self.hdul[0].header["FLUX_SRC"] = "VIZIER" if flux_is_from_vizier else "MEASURED"
        self.hdul[0].header["BKGLVLJY"] = bkg_level_jy

        # 9. Add 1D detection limits
        with Task("Computing 1D detection limits..."):
            # a. In flux
            detlim_1D_jy = []
            for comp_q in completeness:
                r, tr1D = get_radial_profile(transmission_map, aggregate_func = lambda x: np.nanquantile(x, 1-comp_q), pixel2arcsec=self.pixel2arcsec)
                r, detlim1D = get_detlim_curve(detlim_map, detlim_Nsigma=detlim_nsigmas, completeness=comp_q, pixel2arcsec=self.pixel2arcsec)
                detlim_1D_jy.append(detlim1D / tr1D)
            detlim_1D_jy = np.array(detlim_1D_jy)

            # b. Convert to masses and temperatures
            detlim_mass1D, detlim_mass1D_upper, detlim_mass1D_lower = einv_mass(detlim_1D_jy, age_myr, metallicity, distance_pc=distance_pc)
            detlim_mass1D, *_ = einv_mass.sort(detlim_mass1D, detlim_mass1D_upper, detlim_mass1D_lower, detlim_1D_jy)
            detlim_temp1D, detlim_temp1D_upper, detlim_temp1D_lower = einv_temp(detlim_1D_jy, age_myr, metallicity, distance_pc=distance_pc)
            detlim_temp1D, *_ = einv_temp.sort(detlim_temp1D, detlim_temp1D_upper, detlim_temp1D_lower, detlim_1D_jy)
 

        with Task("Saving results..."):
            # a. SNR
            jf_residuals.add_step(
                "SNR", snr_map_corr, header={"SCALE": scale, "OFFSET": offset, "DESC": "Signal-to-noise ratio map, corrected to be gaussian."}
            )
            # b. Fluxes
            jf_residuals.add_step(
                "FLUX_JY", flux_map_corrected, header={"BUNIT": "Jy", "DESC": "Measured flux map"}
            )
            jf_residuals.add_step(
                "LIM_JY", detlim_map_corrected, header={"BUNIT": "Jy", "NSIGMAS": detlim_nsigmas, "DESC": "Nsigma detection limit map in flux."}
            )
            jf_residuals.add_step(
                "LIM_RAW", detlim_map_raw, header={"BUNIT": "Jy", "NSIGMAS": detlim_nsigmas, "DESC": "Nsigma detection limit map in flux, before small sample statistics and transmission correction."}
            )
            # c. Masses
            jf_residuals.add_step(
                "MASS_MJ", mass_map, header={"BUNIT": "MJup", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model}
            )
            jf_residuals.add_step(
                "LIM_MJUP", detlim_mass_map, header={"BUNIT": "MJup", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model, "NSIGMAS": detlim_nsigmas}
            )
            jf_residuals.add_step(
                "TEMP_K", temp_map, header={"BUNIT": "K", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model}
            )
            jf_residuals.add_step(
                "LIM_K", detlim_temp_map, header={"BUNIT": "K", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model, "NSIGMAS": detlim_nsigmas}
            )
            jf_residuals.add_step(
                "TR_MAP", transmission_map, header={"BUNIT": "fraction", "DESC": "Transmission map (important for coronagraphs)."}
            )
            jf_residuals.add_step(
                "SSS_MAP", sss_map, header={"NEL_PIX": npix_per_element, "NSIGMAS": detlim_nsigmas, "DESC": "Small sample statistics correction map for the NSigmas detection limit."}
            )
            jf_residuals.add_step(
                "SEPARCSEC", r, header={"BUNIT": "arcsec", "DESC": "Separation from the star in arcseconds for the 1D detection limit curves."}
            )
            jf_residuals.add_step(
                "DET_COMP", np.array(completeness), header={"BUNIT": "fraction", "DESC": "Completeness levels used for the 1D detection limit curves."}
            )
            jf_residuals.add_step(
                "DET1D_JY", np.array(detlim_1D_jy), header={"BUNIT": "Jy", "NSIGMAS": detlim_nsigmas, "DESC": "1D detection limit curves in flux for the given completeness levels."}
            )
            jf_residuals.add_step(
                "DET1D_MJ", np.array(detlim_mass1D), header={"BUNIT": "MJup", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model, "NSIGMAS": detlim_nsigmas, "DESC": "1D detection limit curves in mass for the given completeness levels."}
            )
            jf_residuals.add_step(
                "DET1D_K", np.array(detlim_temp1D), header={"BUNIT": "K", "AGE_MYR": age_myr, "DIST_PC": distance_pc, "MET_DEX": metallicity, "MODEL": inv_model, "NSIGMAS": detlim_nsigmas, "DESC": "1D detection limit curves in temperature for the given completeness levels."}
            )

        for ext in ["SNR", "FLUX_JY", "LIM_JY", "MASS_MJ", "LIM_MJUP", "TEMP_K", "LIM_K", "LIM_RAW"]:
            jf_residuals.hdul[ext].header["NORTH_UP"] = align2north
            if align2north:
                jf_residuals._set_data(ext, jf_residuals.align2north(jf_residuals.hdul[ext].data))

        self.hdul[0].header["ANALYZED"] = True

        if save_to is not None:
            if os.path.isdir(save_to):
                filename = self.nice_filename("residuals.fits")
                save_to = os.path.join(save_to, filename)
            jf_residuals.save(save_to)
            Message(f"Analysis saved to: {cstr(save_to):g}", "#")


    def plot_analysis(
        self,
        circle_inner:float = None,
        circle_outer:float = None,
        fqpm_width:float = None,
        save_to:str = None
    ):
        """
        Parameters
        ----------
        circle_inner, circle_outer, fqpm_width : float, optional
            Parameters to pass to `plot_image2d()`. Defaults to None.
        save_to : str, optional
            If provided, saves the resulting figure to the given path.

        Notes
        -----
        Should only be used on final residuals!

        The function `jf.analyse(...)` must have been called first.

        All plots are correctly oriented to North, except for the residuals.
        """
        import matplotlib.pyplot as plt
        from .rgrid import plot_image2d, plot_radial_profile
        from .snr_utils_old import nanmedstd, get_radial_profile



        # ---------------------- #
        # !-- Data Retrieval --! #
        # ---------------------- #

        flux_map = self.hdul["FLUX_JY"].data
        mass_map = self.hdul["MASS_MJ"].data
        temp_map = self.hdul["TEMP_K"].data
        snr_map_corr = self.hdul["SNR"].data
        detlim_map = self.hdul["LIM_JY"].data
        detlim_mass_map = self.hdul["LIM_MJUP"].data
        detlim_temp_map = self.hdul["LIM_K"].data
        distance_pc = self.hdul["MASS_MJ"].header["DIST_PC"]
        stellar_flux_jy = self.hdul[0].header["STFLUXJY"]
        stellar_flux_jy = None if np.isnan(stellar_flux_jy) else stellar_flux_jy
        r = self.hdul["SEPARCSEC"].data
        completeness = self.hdul["DET_COMP"].data
        detlim_1D_jy = self.hdul["DET1D_JY"].data
        detlim_1D_mjup = self.hdul["DET1D_MJ"].data
        # detlim_1D_k = self.hdul["DET1D_K"].data
        transmission_map = self.hdul["TR_MAP"].data
        north_up = self.hdul["SNR"].header["NORTH_UP"]
        rot_angle_rad = self.get_rotation() if not north_up else 0.0
        fqpm_rot_angle_deg = np.degrees(rot_angle_rad - self.get_rotation()) - 4.835

        plt.figure(figsize=(20, 13))
        gs = plt.GridSpec(3, 4, height_ratios=[1, 1, 1], wspace=0.5, hspace=0.3)

        plt.suptitle(f"Residuals for {self.target} (pid: {self.pid}, obs: {self.observation_number}, filter: {self.filter})")
        #plt.subplot(2, 4, 1)

        # ------------------------ #
        # !-- Measurement Maps --! #
        # ------------------------ #
    
        # 1. Residuals
        plt.subplot(gs[0, 0])
        plot_image2d(
            self.align2north(self.data) if north_up else self.data,
            symmetric_colorbar=True,
            circle_inner = circle_inner,
            colorbar_shrink=0.7,
            circle_outer = circle_outer,
            colorbar_label="Flux [Jy/pixel]",
            vmax = 3 * nanmedstd(self.data),
            fqpm_width = fqpm_width,
            fqpm_angle = fqpm_rot_angle_deg,
            pixel2arcsec=self.pixel2arcsec
        )
        #gstar = GStar(self.target)
        #gstar.plot(
        #    self.observation_date, rot_angle_rad, radius_arcsec=10, color="black"
        #)
        RGrid.plot_north_east(
            rot_angle_rad
        )
    
        # 2. Flux
        #plt.subplot(2, 4, 2)
        plt.subplot(gs[0, 1])
        plt.title("Flux map")
        plot_image2d(
            flux_map,
            symmetric_colorbar=False,
            circle_inner = circle_inner,
            colorbar_shrink=0.7,
            circle_outer = circle_outer,
            colormap="plasma",
            colorbar_label="Flux [Jy]",
            fqpm_angle = fqpm_rot_angle_deg,
            fqpm_width = fqpm_width,
            qmax=1,
            pixel2arcsec=self.pixel2arcsec
        )
        # 3. Mass
        #plt.subplot(2, 4, 3)
        plt.subplot(gs[0, 2])
        plt.title("Mass map")
        plot_image2d(
            mass_map,
            symmetric_colorbar=False,
            circle_inner = circle_inner,
            colorbar_shrink=0.7,
            circle_outer = circle_outer,
            colormap="inferno",
            colorbar_label=r"Mass [$M_{Jup}$]",
            qmax=1,
            fqpm_angle = fqpm_rot_angle_deg,
            fqpm_width=fqpm_width,
            pixel2arcsec=self.pixel2arcsec
        )
        # 4. Temperature
        #plt.subplot(2, 4, 4)
        plt.subplot(gs[0, 3])
        plt.title("Temperature map")
        plot_image2d(
            temp_map,
            symmetric_colorbar=False,
            circle_inner = circle_inner,
            colorbar_shrink=0.7,
            circle_outer = circle_outer,
            colormap="magma",
            colorbar_label=r"Temperature [K]",
            fqpm_angle = fqpm_rot_angle_deg,
            qmax=1,
            fqpm_width=fqpm_width,
            pixel2arcsec=self.pixel2arcsec
        )
    
        # --------------------- #
        # !-- Detlim Curves --! #
        # --------------------- #
    
        # 1. Transmission map
        plt.subplot(gs[2, 0])
        plt.title("Transmission map")
        plot_image2d(
            transmission_map,
            circle_inner = circle_inner,
            circle_outer = circle_outer,
            colormap="hsv",
            colorbar_label=r"Transmission",
            colorbar_shrink=0.7,
            vmax=1,
            vmin=0,
            pixel2arcsec=self.pixel2arcsec
            #fqpm_angle = fqpm_rot_angle_deg,
            #fqpm_width=fqpm_width
        )
        # get ax position
        ax_pos = plt.gca().get_position()
    
    
        # 1. Flux detlim
        plt.subplot(gs[2, 1])
        plt.title("Flux detection limits")
        
        cc_cmap = plt.get_cmap("plasma")
        for i, comp_q in enumerate(completeness):
            cc1D = detlim_1D_jy[i]
            plot_radial_profile(
                r, cc1D,
                label=f"{comp_q:.1%} completeness", color=cc_cmap(i/len(completeness)),
                distance_pc=distance_pc if i == 0 else None,
                contrast_scale=stellar_flux_jy if i == 0 else None,
            )
        plt.legend()
        xmin, xmax = np.nanmin(r), np.nanmax(r)
        if circle_inner is not None:
            xmin = circle_inner
        if circle_outer is not None:
            xmax = circle_outer
        plt.xlim(xmin, xmax)
        plt.ylabel("Detection limit [Jy]")
        # set ax pos and all
        current_ax_pos = plt.gca().get_position()
        plt.gca().set_position([current_ax_pos.x0, current_ax_pos.y0, ax_pos.width, ax_pos.height])

        plt.subplot(gs[2, 2])
        plt.title("Mass detection limits")
        cc_cmap = plt.get_cmap("inferno")
        for i, comp_q in enumerate(completeness):
            cc1D = detlim_1D_mjup[i]
            plot_radial_profile(
                r, cc1D,
                label=f"{comp_q:.1%} completeness", color=cc_cmap(i/len(completeness)),
                distance_pc=distance_pc if i == 0 else None
            )
        plt.legend()
        plt.xlim(xmin, xmax)
        plt.ylabel(r"Detection limit [$M_{Jup}$]")
        current_ax_pos = plt.gca().get_position()
        plt.gca().set_position([current_ax_pos.x0, current_ax_pos.y0, ax_pos.width, ax_pos.height])
    
        plt.subplot(gs[2, 3])
        plt.title(r"Azimutal $\sigma$")
        cc_cmap = plt.get_cmap("Set1")
        # 1. Measure the 

        plt.yscale("log")
        
        r, azim_std = get_radial_profile(
            self.data, pixel2arcsec=self.pixel2arcsec
        )
        r, azim_error = get_radial_profile(
            self.error, pixel2arcsec=self.pixel2arcsec, aggregate_func=np.nanmedian
        )
        r, azim_photon_noise = get_radial_profile(
            self.photon_noise, pixel2arcsec=self.pixel2arcsec, aggregate_func=np.nanmedian
        )
        r, azim_read_noise = get_radial_profile(
            self.read_noise, pixel2arcsec=self.pixel2arcsec, aggregate_func=np.nanmedian
        )
        r, azim_flat_noise = get_radial_profile(
            self.flat_noise, pixel2arcsec=self.pixel2arcsec, aggregate_func=np.nanmedian
        )
        colors = [
            "black", "red", "darkblue", "darkgreen", "goldenrod"
        ]
        for i, (label, azim) in enumerate([
            ("Measured", azim_std),
            ("Expected", azim_error),
            ("Photon noise", azim_photon_noise),
            ("Read noise", azim_read_noise),
            ("Flat noise", azim_flat_noise)
        ]):
            plot_radial_profile(
                r, azim,
                label=label, color=colors[i],
                distance_pc=distance_pc if i == 0 else None,
                linestyle="-" if i in [0, 1] else "--"
            )
        plt.legend(fontsize=8)
        plt.xlim(xmin, xmax)
        plt.ylabel(r"Azimutal $\sigma$ [Jy/pixel]")
        plt.xlabel("Separation [arcsec]")

        current_ax_pos = plt.gca().get_position()
        plt.gca().set_position([current_ax_pos.x0, current_ax_pos.y0, ax_pos.width, ax_pos.height])    
    
    
        circle_inner = circle_inner * distance_pc if circle_inner is not None else None
        circle_outer = circle_outer * distance_pc if circle_outer is not None else None
        fqpm_width = fqpm_width * distance_pc if fqpm_width is not None else None
            
        
    
    
        # ------------------- #
        # !-- Detlim Maps --! #
        # ------------------- #
    
        #plt.subplot(2, 4, 5)
        plt.subplot(gs[1, 0])
        plt.title("SNR map")
        plot_image2d(
            snr_map_corr,
            circle_inner = circle_inner,
            colorbar_shrink=0.7,
            circle_outer = circle_outer,
            vmax=15,
            vmin=-5,
            colormap="snr[5, 0.75]",
            colorbar_label="SNR",
            distance_pc=distance_pc,
            fqpm_angle = fqpm_rot_angle_deg,
            fqpm_width=fqpm_width,
            pixel2arcsec=self.pixel2arcsec
        )
        #plt.subplot(2, 4, 6)
        plt.subplot(gs[1, 1])
        plt.title("Detection limit map")
        
        plot_image2d(
            detlim_map,
            symmetric_colorbar=False,
            circle_inner = circle_inner,
            circle_outer = circle_outer,
            colormap="plasma",
            colorbar_label=r"5 $\sigma$ detection limit [Jy]",
            colorbar_shrink=0.7,
            log_scale=True,
            qmax=1,
            distance_pc=distance_pc,
            pixel2arcsec=self.pixel2arcsec
            #fqpm_angle = fqpm_rot_angle_deg,
            #fqpm_width=fqpm_width
        )
        #plt.subplot(2, 4, 7)
        plt.subplot(gs[1, 2])
        plt.title("Detection limit mass map")
        plot_image2d(
            detlim_mass_map,
            symmetric_colorbar=False,
            circle_inner = circle_inner,
            circle_outer = circle_outer,
            colormap="inferno",
            colorbar_label=r"5 $\sigma$ detection limit [M$_{Jup}$]",
            colorbar_shrink=0.7,
            log_scale=True,
            qmax=1,
            distance_pc=distance_pc,
            pixel2arcsec=self.pixel2arcsec
            #fqpm_angle = fqpm_rot_angle_deg,
            #fqpm_width=fqpm_width
        )
        #plt.subplot(2, 4, 8)
        plt.subplot(gs[1, 3])
        plt.title("Detection limit temperature map")
        plot_image2d(
            detlim_temp_map,
            circle_inner = circle_inner,
            circle_outer = circle_outer,
            colormap="magma",
            colorbar_label=r"5 $\sigma$ detection limit [K]",
            colorbar_shrink=0.7,
            log_scale=True,
            qmax=1,
            distance_pc=distance_pc,
            pixel2arcsec=self.pixel2arcsec
            #fqpm_angle = fqpm_rot_angle_deg,
            #fqpm_width=fqpm_width
        )
    
    
        if save_to is not None:
            if os.path.isdir(save_to):
                if circle_outer is None:
                    circle_outer = 0.0
                if circle_inner is None:
                    circle_inner = 0.0
                if fqpm_width is None:
                    fqpm_width = 0.0
    
                filename = self.nice_filename("residuals.fits").replace(".fits", f"plot-{circle_outer*10:.0f}-{circle_inner*10:.0f}-{fqpm_width*10:.0f}.png")
                save_to = os.path.join(save_to, filename)
            plt.savefig(save_to, dpi=300)
            Message(f"Analysis plot saved to: {cstr(save_to):g}", "#")
    
    
        plt.show()


    # --------------------------- #
    # !-- Analysis Properties --! #
    # --------------------------- # 

    @property
    def has_analysis(self) -> bool:
        """
        Returns True if the `JFits` object has been analyzed with `analyse()`.
        """
        return self.hdul[0].header.get("ANALYZED", False)

    def assert_analysis(self):
        """
        Raises an error if the `JFits` object has not been analyzed with `analyse()`.
        """
        if not self.has_analysis:
            raise ValueError("The JFits object has not been analyzed. Please call `analyse()` first (but only if the current `JFits` object corresponds to residuals).")

    @property
    def residuals(self) -> np.ndarray:
        """
        Returns the residuals of the `JFits` object.
        """
        return self.data

    @property
    def snr_map(self) -> np.ndarray:
        """
        Returns the SNR map extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["SNR"].data

    @property
    def flux_map(self) -> np.ndarray:
        """
        Returns the flux map extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["FLUX_JY"].data

    @property
    def detlim_map_jy(self) -> np.ndarray:
        """
        Returns the detection limit map extracted from the residuals, in Jy.
        """
        self.assert_analysis()
        return self.hdul["LIM_JY"].data

    @property
    def detlim_map_raw(self) -> np.ndarray:
        """
        Returns the detection limit map extracted from the residuals, before small sample statistics and transmission correction, in Jy.
        Use this when extrapolating contrast curves, then apply corrections again.
        """
        self.assert_analysis()
        return self.hdul["LIM_RAW"].data

    @property
    def mass_map(self) -> np.ndarray:
        """
        Returns the mass map extracted from the residuals, in Mjup.
        """
        self.assert_analysis()
        return self.hdul["MASS_MJ"].data

    @property
    def detlim_map_mjup(self) -> np.ndarray:
        """
        Returns the detection limit map extracted from the residuals, in Mjup.
        """
        self.assert_analysis()
        return self.hdul["LIM_MJUP"].data

    @property
    def temp_map(self) -> np.ndarray:
        """
        Returns the temperature map extracted from the residuals, in K.
        """
        self.assert_analysis()
        return self.hdul["TEMP_K"].data

    @property
    def detlim_map_k(self) -> np.ndarray:
        """
        Returns the detection limit map extracted from the residuals, in K.
        """
        self.assert_analysis()
        return self.hdul["LIM_K"].data

    @property
    def transmission_map(self) -> np.ndarray:
        """
        Returns the transmission map extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["TR_MAP"].data

    @property
    def sss_map(self) -> np.ndarray:
        """
        Returns the small sample statistics correction map extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["SSS_MAP"].data

    @property
    def detlim_1D_sep_arcsec(self) -> np.ndarray:
        """
        Returns the separations in arcseconds for the 1D detection limit curves extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["SEPARCSEC"].data

    @property
    def detlim_1D_jy(self) -> np.ndarray:
        """
        Returns the 1D detection limit curves extracted from the residuals, in Jy.
        """
        self.assert_analysis()
        return self.hdul["DET1D_JY"].data

    @property
    def detlim_1D_mjup(self) -> np.ndarray:
        """
        Returns the 1D detection limit curves extracted from the residuals, in Mjup.
        """
        self.assert_analysis()
        return self.hdul["DET1D_MJ"].data

    @property
    def detlim_1D_k(self) -> np.ndarray:
        """
        Returns the 1D detection limit curves extracted from the residuals, in K.
        """
        self.assert_analysis()
        return self.hdul["DET1D_K"].data

    @property
    def detlim_1D_completeness(self) -> np.ndarray:
        """
        Returns the completeness levels for the 1D detection limit curves extracted from the residuals.
        """
        self.assert_analysis()
        return self.hdul["DET_COMP"].data

    @property
    def stellar_flux_jy(self) -> float:
        """
        Returns the stellar flux in Jy used for the analysis.
        """
        self.assert_analysis()
        return self.hdul[0].header["STFLUXJY"]

    @property
    def bkg_level_jy(self) -> float:
        """
        Returns the background level in Jy used for the analysis.
        """
        self.assert_analysis()
        return self.hdul[0].header["BKGLVLJY"]

