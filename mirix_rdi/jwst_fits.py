
import os
from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import copy


from .conversion_utils import flux_Mjysr_to_jypxl
from .fft_utils import *
from .bkgsub_utils import remove_background, remove_detector_artifacts
from .bkgobj_utils import *
from .bkgjwst_utils import *
from oplanet import is_star_alias, get_photometry_jy, SFilter
from .flux_measurement_utils import measure_flux
from .psf_utils import get_psf
from .plot_utils import plot_image2d, plot_radial_profile, plot_north_east, plotf
from .rdi_utils import get_radial_mask
from .contrast_curve_utils import get_radial_profile, get_contrast_curve
from .photon_noise_utils import get_n_electrons
from oakley import *
import datetime
from .decorators import check_imports




class JFits:
    """
    Class to handle JWST FITS files, with convinient methods to access the data and header,
    and error propagation.

    Handles UNCAL, RATE, RATEINT, CAL and CALINTS files.
    """
    
    def __init__(self, filepath, convert2jy:bool = True):
        """
        Loads a JWST FITS file and initializes the JFits object.

        Parameters
        ----------
        filepath: str
            Path to the fits file. Must be a `uncal.fits`, `rate.fits`, `rateints.fits`, `cal.fits` or `calints.fits` file from the JWST pipeline.
        convert2jy: bool, optional
            Wether to convert the data from MJy/sr to Jy/pixel.
        """
        assert os.path.isfile(filepath), f"File '{filepath}' does not exist."
        self.filepath = filepath
        
        # open the file
        self.hdul = fits.open(filepath, memmap=False)
        
        if convert2jy:
            self.convert_to_jy()
    
    def copy(self) -> 'JFits':
        """
        Shallow copy of the JFits object with a deep copy of the HDUList.
        """
        new_obj = copy.copy(self) # shallow copy
        new_obj.hdul = copy.deepcopy(self.hdul) # deep copy of the hdul
        new_obj.filepath = self.filepath.replace(".fits", "_copy.fits")
        return new_obj
    
    
    # -------------- #
    # !-- Header --! #
    # -------------- #
    
    @property
    def header(self) -> str:
        """Return the primary header of the FITS file."""
        return self.hdul[0].header
    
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
        """
        return self.hdul[0].header['TARGPROP']
    
    @property
    def _target(self) -> str:
        """
        Return a catalog comaptible name for the target. Using the `target` attribute returns how the porposer names the star.
        """
        return self.hdul[0].header['TARGNAME']

    
    def is_target(self, name: str) -> bool:
        """
        Check if the target name matches the given name.
        """
        return is_star_alias(self._target, name)
    
    # simulation stuff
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
    def pid(self) -> str:
        """
        Returns the proposal ID.
        """
        return self.hdul[0].header['PROGRAM'].strip()
    
    @property
    def filter(self) -> str:
        """
        Returns the filter name used in the observation.
        """
        return self.hdul[0].header['FILTER'].strip()

    def get_filter(self) -> SFilter:
        """
        Returns the FilterProfileMIRI object for the filter used in the observation.
        """
        return SFilter(self.filter, facility="JWST")
    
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
        Returns the dither position index (1-based). This returns 1 if no dithering.
        """
        return self.dither_info['i_pos']
        
    
    @property
    def dither_info(self) -> dict:
        return {
            "pattern": self.dither_pattern,
            "n": self.hdul[0].header.get('NUMDTHPT', 1),
            "i_pos": self.hdul[0].header.get('PATT_NUM', 1)
        }
        
    @property
    def dither_pos_arcsec(self) -> np.ndarray:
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
        Coordinates of the target in pixels (X, Y) in the image (so relative to
        bottom left corner).
        """
        ra = self.header["TARG_RA"]
        dec = self.header["TARG_DEC"]

        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
        wcs = self.wcs
        x, y = wcs.world_to_pixel(coord)
        return np.array((x, y))
    
    @property
    def image_center_position_arcsec(self) -> np.ndarray:
        """
        Coordinates of the image center in arcseconds.
        """
        x_center, y_center = (np.array(self.data.shape) - 1) / 2 * 0.11  # arcsec
        return np.array((x_center, y_center))
    
    @property
    def target_position_arcsec(self) -> np.ndarray:
        """
        Coordinates, relative t the center of the image,
        of the target in arcseconds.
        """
        dither_coords = self.dither_pos_arcsec
        center_coords = self.image_center_position_arcsec
        target_coords_arcsec = self.target_position * 0.11  # arcsec
        return target_coords_arcsec - center_coords
        
    
    @property
    def unit(self) -> str:
        """
        Return the unit of the data in the first extension. Should be MJy/sr, unless converted.
        """
        return self.hdul[1].header['BUNIT'].strip()
    
    
    # segment stuff
    @property
    def n_segments(self) -> int:
        """
        Returns the total number of segments for this observation.
        """
        return self.hdul[0].header.get('EXSEGTOT', 1)
    
    @property
    def segment_index(self) -> int:
        """
        Returns the index of this segment (1-based) in all segments.
        """
        return self.hdul[0].header.get('EXSEGNUM', 1)
    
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
    def unique_observation_id(self) -> str:
        """
        Returns a unique observation ID from the FITS header. Help identifying
        segments files corresponding to the same observation.
        """
        return self.hdul[0].header['OBS_ID'].strip()
    
    @property
    def unique_observation_id_with_dither(self) -> str:
        """
        Two different dither can have the same unique observation ID. This adds the dither index to make it unique.
        """
        return self.unique_observation_id + "d" + (str(self.dither_i) if self.dither else '0') + "o" + str(self.observation_number)
    
    
    def info(self) -> str:
        """Print information about the FITS file."""
        print(self.hdul.info())
        
    def display(self) -> None:
        """
        Shows every important information (target, filter, subarray, exposure time, ... --> everything)
        """
        Message("JFits Metadata:").list({
            "Filepath": self.filepath,
            "Target": cstr(self.target).cyan().bold() + f" ({self._target})",
            "Proposal ID": self.pid,
            "Observation Number": cstr(self.observation_number).cyan().bold(),
            "Unique Observation ID": self.unique_observation_id,
            "Date of Observation": self.observation_date,
            "Day of Year": self.day_of_year,
            "Filter": cstr(self.filter).yellow().bold(),
            "Subarray": self.subarray,
            "Exposure Time (s)": cstr(self.exposure_time_s).yellow().bold(),
            "Number of Groups": self.ngroups,
            "Total number of Integrations": self.nints,
            "Integration Range": self.integration_range,
            "Integration Count": self.integration_count,
            "Number of Segments": self.n_segments,
            "Segment Index": self.segment_index,
            "Readout Pattern": self.readout_pattern,
            "Unit": self.unit,
            "Shape": self.data.shape,
            "HDUL extensions": [ext.name for ext in self.hdul],
            
        })

    def __repr__(self) -> str:
        return f"JFits(target={self.target}, obs={self.observation_number}, shape={self.data.shape}, unit={self.unit})"

    def __str__(self) -> str:
        return self.filepath
        
    
    # ------------ #
    # !-- Data --! #
    # ------------ #
    
    def _get_data(self, ext:str):
        if ext not in self.hdul:
            return np.full_like(self.data, np.nan)
        return self.hdul[ext].data
    
    # image
    @property
    def data(self):
        """Return the data of the first extension."""
        return self.hdul['SCI'].data
    
    @data.setter
    def data(self, new_data: np.ndarray):
        """Set the data of the first extension."""
        assert new_data.shape == self.hdul['SCI'].data.shape, "New data must have the same shape as the existing data."
        self.hdul['SCI'].data = new_data
    
    @property
    def shape(self):
        """Return the shape of the data array."""
        return self.data.shape
    
    # full uncertainty
    @property
    def data_error(self):
        """Return the error data of the second extension (standard deviation)."""
        return self._get_data('ERR')
    
    # data quality
    @property
    def data_quality(self):
        """Return the data quality array of the third extension."""
        return self._get_data('DQ')
    
    # photon noise
    @property
    def data_varpoisson(self):
        """Return the poisson variance data of the fourth extension."""
        return self._get_data('VAR_POISSON')
    
    @property
    def data_photonnoise(self):
        """
        Returns sqrt(data_varpoisson), i.e., the photon noise standard deviation.
        """
        return np.sqrt(self.data_varpoisson)
    
    # read noise
    @property
    def data_varread(self):
        """Return the read noise variance data of the fifth extension."""
        return self._get_data('VAR_RNOISE')
    
    @property
    def data_readnoise(self):
        """
        Returns sqrt(data_varread), i.e., the read noise standard deviation.
        """
        return np.sqrt(self.data_varread)
    
    # flat noise?
    @property
    def data_varflat(self):
        """Return the flat noise variance data of the sixth extension."""
        return self._get_data('VAR_FLAT')
    
    @property
    def data_flatnoise(self):
        """
        Returns sqrt(data_varflat), i.e., the flat noise standard deviation.
        """
        return np.sqrt(self.data_varflat)
    
    @property
    def wcs(self):
        """Return the WCS object from the first extension."""
        from astropy.wcs import WCS
        return WCS(self.hdul[1].header)
    
    def get_target_coords(self, pixel_space:bool = False) -> tuple[float, float]:
        """
        Returns the target coordinates in RA, Dec (degrees, from header) or pixel space.
        This won't work if the image has been cropped or shifted.
        """
        # TARG_RA =   15.899270323747764 / [deg] Target RA at mid time of exposure        
        # TARG_DEC=   -55.26548388171485 / [deg] Target Dec at mid time of exposure  # in the header
        ra = self.header['TARG_RA']
        dec = self.header['TARG_DEC']
        if pixel_space:
            x, y = self.wcs.wcs_world2pix(ra, dec, 0) # 0-based
            return (x, y)
        return (ra, dec)

    
    
    # ------------------ #
    # !-- Background --! #
    # ------------------ #

    def get_etc(
        self,
        background: bool = True,
        psf: bool = True,
        photon_noise: bool = True,
    ) -> np.ndarray:
        """
        Returns as a sum the contributions from the background, the PSF and the photon noise,
        as expected from known stellar flux and background level. The PSF is aligned to
        the star's position.
        """
        # TODO: resume here (also add automatic centering for coronagraph pliz)
    
    def get_etc_bkg(self) -> float:
        """
        Returns the expected background level from the JWST ETC for this target, filter, and observation date.
        Returns in the same unit as the data (MJy/sr or Jy/pixel).
        """
        bkg_mjysr = get_jwst_background(
            self._target,
            self.filter,
            self.observation_date
        )
        if self.unit.lower() == 'jy/pixel':
            return flux_Mjysr_to_jypxl(bkg_mjysr)
        else:
            return bkg_mjysr
        
    def measure_bkg(self) -> np.ndarray:
        """
        Measure background level in the image by removing background
        and looking at what was removed.
        """
        data_nobkg = remove_background(self.data)
        return self.data - data_nobkg
        
        
    def get_bkg_noise_etc(self) -> float:
        """
        Returns the expected background noise level from the JWST ETC for this target, filter, and observation date.
        Returns in the same unit as the data (MJy/sr or Jy/pixel).
        """
        bkg_photon_noise = 1/np.sqrt(get_n_electrons(
            flux_Mjysr_to_jypxl(get_jwst_background(
                self._target,
                self.filter,
                self.observation_date
            )),
            filter = self.filter,
            exposure_time_s = self.segment_exposure_time_s
        )) # relative photon noise on background
        return self.get_etc_bkg() * bkg_photon_noise  # absolute photon noise on background
    
    
    # ------------------------ #
    # !-- Flux Measurement --! #
    # ------------------------ #
    
    def measure_flux(self) -> float:
        """
        Returns the measured flux of the target in the image,
        in the same unit as the data (MJy/sr or Jy/pixel).
        """
        return measure_flux(
            remove_background(self.data),
            self.filter
        )
        
    def retrieve_photometry(self, show:bool=False) -> u.Quantity:
        """
        Returns the photometry of the target in Jy.
        """
        return get_photometry_jy(
            self._target,
            self.filter,
            show = show
        )
        
    def get_photon_noise_estimate(self) -> np.ndarray:
        """
        Returns an estimate of the photon noise.
        """
        flux_electrons = get_n_electrons(
            self.data,
            self.filter,
            exposure_time_s=self.segment_exposure_time_s
        )
        return self.data / np.sqrt(flux_electrons)
    
    def get_psf_etc(self) -> np.ndarray:
        """
        Returns the PSF for the current filter, retrieved from stsci.
        """
        psf = get_psf(
            self.filter,
            fov_pixels=self.data.shape[0], # assuming 0.11 arcsec/pixel
        ) # normalized to 1 anyway
        psf = psf * self.measure_flux()
        # let's align the psf on data
        dx, dy = get_optimal_shift(self.data, psf)
        psf = shift_image(psf, dx, dy, no_fft=False)
        return psf
    
    def get_equivalent_image(self) -> np.ndarray:
        """
        Returns an image containing:
            - the PSF scaled to the measured flux, aligned to the observed image
            - the bacground level estimated from the image
            - the photon noise associated to the measured flux
            - the photon noise associated to the background
        
        Returns
        -------
        np.ndarray
            The equivalent image.
            
        Notes
        -----
        Use jf.data = jf.get_equivalent_image() and then plot to see wether the results are consistent.
        """
        psf = self.get_psf_etc() # rights away at the correct flux
        bkg = self.measure_bkg()
        flux = psf + bkg 
        
        # from flux, estimate the corresponding photon noise
        flux_e = get_n_electrons(
            flux_per_pxl=flux,
            filter=self.filter,
            exposure_time_s=self.exposure_time_s
        )
        noisy_flux_e = np.random.poisson(flux_e)
        # scale it back to flux # noisy_flux_e / flux_e = noisy_flux_jy / flux_jy => 
        return noisy_flux_e * flux / flux_e
    

    # ----------- #
    # !-- PSF --! #
    # ----------- #


    def get_psf(self) -> np.ndarray:
        """
        Returns an align, scaled, cropped synthetic PSF for the filter used in the observation.
        """
        psf = get_psf(
            self.filter,
            fov=max(self.data.shape) * 0.11, # arcsec, make sure the psf is large enough to cover the whole image
        )
        image_array2d = remove_background(self.data)
        psf = align_image(psf, image_array2d)
        residuals = apply_rdi(image_array2d, psf, allow_intercept=False)
        scaled_psf = image_array2d - residuals
        return scaled_psf
        
    
    
    # ------------- #
    # !-- Plots --! #
    # ------------- #
    
    @plotf
    def plot(self, offset_flux: float = 0) -> None:
        """
        Plots successively: data, error, data quality, poisson str, read std, varflat std.
        on the first 2 rows and 3 columns.
        Then on the last 2 rows and 3 columns put all together: star flux, background flux, detection limits, azimutal std, total noise, photon noise, estimated photon noise, read noise, flat noise.
        
        Notes
        -----
        This function should not be called after background removal.
        """
        self.data += offset_flux  # apply offset if needed (a removed background)
        
        plt.figure(figsize=(15, 20))
        grid = GridSpec(4, 3)
        
        # 1. The image
        plt.subplot(grid[0, 0])
        plt.title(f'{self.target} - Data')
        plot_image2d(self.data, colorbar_label=f'Flux ({self.unit})')
        # add the north and east arrows
        plot_north_east(self.wcs)
        
        # 2. The error
        plt.subplot(grid[0, 1])
        plt.title('Error Map (Photon + Read + Flat)')
        plot_image2d(self.data_error, colorbar_label=f'Error ({self.unit})')
        
        # 3. The data quality
        plt.subplot(grid[0, 2])
        plt.title('Data Quality Map')
        plot_image2d((self.data_quality > 0).astype(int), colorbar_label='DQ Flags')
        
        # 4. Poisson noise
        plt.subplot(grid[1, 0])
        plt.title('Poisson Noise Map')
        plot_image2d(self.data_photonnoise, colorbar_label=f'Poisson Noise ({self.unit})')
        
        # 5. Read noise
        plt.subplot(grid[1, 1])
        plt.title('Read Noise Map')
        plot_image2d(self.data_readnoise, colorbar_label=f'Read Noise ({self.unit})')
        
        # 6. Flat noise
        plt.subplot(grid[1, 2])
        plt.title('Flat Noise Map')
        plot_image2d(self.data_flatnoise, colorbar_label=f'Flat Noise ({self.unit})')
        
        # 7. Build radial profiles
        r, radial_flux = get_radial_profile(self.data, aggregate_func=np.nanmean, star_array2d=self.data)
        r, azimutal_std = get_radial_profile(self.data, aggregate_func=np.nanstd, star_array2d=self.data)
        r, detection_limits = get_contrast_curve(self.data, filter=self.filter, star_array2d=self.data)
        r, radial_photonnoise = get_radial_profile(self.data_photonnoise, aggregate_func=np.nanmean, star_array2d=self.data)
        r, radial_readnoise = get_radial_profile(self.data_readnoise, aggregate_func=np.nanmean, star_array2d=self.data)
        r, radial_flatnoise = get_radial_profile(self.data_flatnoise, aggregate_func=np.nanmean, star_array2d=self.data)
        r, radial_error = get_radial_profile(self.data_error, aggregate_func=np.nanmean, star_array2d=self.data)
        r, radial_photonnoise_estimate = get_radial_profile(self.get_photon_noise_estimate(), aggregate_func=np.nanmean, star_array2d=self.data)
        background_level = self.get_etc_bkg()
        
        # 8. Plot flux
        plt.subplot(grid[2:, :])
        plt.title('Radial Profiles')
        plt.plot(r, radial_flux, label='Star Flux', color='black')
        plt.axhline(background_level, color='gray', linestyle='--', label='ETC Background Level')
        plt.text(
            x = 5, # arcsec
            y = background_level * 2, # we are in Log Scale,
            s = f'Flux (star and background)',
            color = 'black',
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='black')
        )
            
        # 9. Plot detection limits
        plt.plot(r, detection_limits, label=r'5$\sigma$ Detection Limits', color='cyan', linestyle='-.')
        plt.text(
            x = 5, # arcsec
            y = 2 * np.median(detection_limits),
            s = "Detection limits",
            color = 'cyan',
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='cyan')
        )
        
        # 10. Plot measured noise
        plt.plot(r, azimutal_std, label='Measured Noise', color='purple', linestyle=':')
        plt.text(
            x = 5, # arcsec
            y = 2 * np.median(azimutal_std),
            s = "Measured Noise",
            color = 'purple',
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='purple')
        )
        
        # 11. Plot noise in data
        plt.plot(r, radial_error, label='Total Noise (Error Map)', color='darkblue')
        plt.text(
            x = 5, # arcsec
            y = 2 * np.median(radial_error),
            s = "Total Noise (Error Map)",
            color = 'darkblue',
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='darkblue')
        )
        plt.plot(r, radial_photonnoise, label='Photon Noise', color='darkred', linestyle='-.')
        plt.plot(r, radial_photonnoise_estimate, label='Photon Noise Estimate', color='goldenrod', linestyle='--')
        
        # 12. Plot read and flat noise
        plt.plot(r, radial_readnoise, label='Read Noise', color='darkgreen', linestyle=':')
        plt.plot(r, radial_flatnoise, label='Flat Noise', color='brown', linestyle=':')
        plt.text(
            x = 5, # arcsec
            y = 2 * np.median(radial_readnoise),
            s = "Read Noise",
            color = 'darkgreen',
            bbox = dict(facecolor='white', alpha=0.8, edgecolor='darkgreen')
        )
        
        
        
        plt.yscale('log')
        plt.xlim(left=0, right = 10) # no need to go further
        plt.ylabel(f'Flux and Noise ({self.unit})')
        plt.xlabel('Separation (arcsec)')
        plt.legend()
        plt.tight_layout()
        #plt.show() # handled by decorator
        
        self.data -= offset_flux  # revert offset if applied
        
        return
        
    
    # --------------- #
    # !-- Methods --! #
    # --------------- #
    
    def apply(self, function, data_exts:list[str] = ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']):
        """
        Apply a function to the data arrays in the specified extensions.
        
        Notes:
        ------
        0 is nothing (header), 1 is data, 2 is error, 3 is dq, 4 is varpoisson, 5 is varread.
        """
        for ext in data_exts:
            if ext in self.hdul:
                try:
                    self.hdul[ext].data = function(self.hdul[ext].data)
                except Exception as e:
                    Message(f"Error applying function to extension '{ext}': {e}", "!")
            else:
                Message(f"Extension '{ext}' not found in FITS file, skipping.", "?")
            
            
    # --------------------- #
    # !-- Preprocessing --! #
    # --------------------- #
    
    # all the things that must be applied togther on all maps
    
    def convert_to_jy(self):
        """Convert the data from MJy/sr to Jy (per pixel)."""
        if self.unit.lower() == 'jy/pixel':
            Message("Data is already in Jy/pixel, no conversion needed.", "?")
            return  # already in Jy/pixel
        assert "mjy" in self.unit.lower() and "sr" in self.unit.lower(), f"Data is not in MJy/sr, but {self.unit}."
        
        self.apply(flux_Mjysr_to_jypxl, data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT'])
        self.apply(flux_Mjysr_to_jypxl, data_exts=['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']) # all are var -> need to apply a second time
        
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
        self.apply(fill_nans_image) 
        
    def remove_bad_pixels(self):
        """
        Locate bad pixels in the data. Sets to Nan across all data extensions and updates DQ map.
        Run fill_nans() next.
        """
        bad_pixels_mask = np.isnan(remove_bad_pixel(self.data))
        self.apply(
            lambda data: np.where(bad_pixels_mask, np.nan, data),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']
        )
        self.fill_nans()
        
        
    def crop(self, fov_arcsec:float, pixel_scale_arcsec:float=0.11):
        """
        Crop the data to a square field of view of size fov_arcsec x fov_arcsec, centered.
        """
        self.apply(
            lambda data: crop_image(data, fov_arcsec=fov_arcsec, pixel_scale_arcsec=pixel_scale_arcsec),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        )
    
    def crop_to(self, shape:tuple[int, int]):
        """
        Crop the data to a given shape, centered.
        """
        self.apply(
            lambda data: crop_to(data, shape=shape),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        )

    def shift(self, dx:float, dy: float, no_fft=False):
        """
        Shift the data by (dx, dy) pixels.
        Positive dx shifts to the right, positive dy shifts down.
        """
        self.apply(
            lambda data: shift_image(data, dx=dx, dy=dy, no_fft = no_fft),
            data_exts=['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        )    
        
    def center(self, no_fft:bool = True):
        """
        Center the star in the image using a 2D Gaussian fit.
        """
        dx, dy = find_star_position(self.data, centered = True)
        self.shift(-dx, -dy, no_fft=no_fft)
        
        
    def align(self, image_array2d:np.ndarray, no_fft:bool = False):
        """
        Align the star in the image to the star in the provided image.
        """
        dx, dy = get_optimal_shift(image_array2d, self.data)
        self.shift(dx, dy, no_fft=no_fft)
    
    
    # ---------- #
    # !-- IO --! #
    # ---------- #
        
    def save(self, output_path: str):
        assert output_path != self.filepath, "Output path must be different from input path to avoid overwriting."
        assert self.unit != 'Jy/pixel', "Data has been converted to Jy/pixel, cannot save, data should be in MJy/sr."
        self.hdul.writeto(output_path, overwrite=True)
        

    # ----------------------- #
    # !-- North Alignment --! #
    # ----------------------- #

    def align2north(
        self,
        image_array2d: np.ndarray
    ) -> np.ndarray:
        """
        Rotates the image, assumed to have the same orientation as the present `JFits` object,
        (for instance residuals) to align with north up, east left, based on the WCS of the present
        `JFits` object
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
        )
        
        
    # --------------------- #
    # !-- Segment Stuff --! #
    # --------------------- #
    
    @staticmethod
    def get_jfits(*args):
        """
        Get a JFits object from either a single file, a list of files, or multiple file arguments.
        
        Parameters:
        -----------
        *args: str or JFits or list of strings or list of JFits
            Either a single filepath string, a list of filepath strings, multiple filepath strings,
            a single JFits object, a list of JFits objects, or multiple JFits objects.
        """
        if len(args) == 1:
            # is it a list?
            if isinstance(args[0], list):
                args = args[0]
        assert not any(isinstance(args[i], list) for i in range(len(args))), "If passing a list, only pass one argument (the list itself)."
        
        if len(args) == 1:
            # single file
            if isinstance(args[0], JFits):
                return args[0]
            else:
                assert isinstance(args[0], str), "Single argument must be a filepath string or a JFits object."
                assert os.path.isfile(args[0]), f"File '{args[0]}' does not exist."
                return JFits(args[0])
        else:
            args = [arg.filepath if isinstance(arg, JFits) else arg for arg in args]
            assert all([isinstance(arg, str) for arg in args]), "All arguments must be filepath strings or JFits objects."
            assert all([os.path.isfile(arg) for arg in args]), "One or more files do not exist."
            return JFits.combine_segments(args)
            

    @staticmethod
    def combine_segments(filepaths: list, data_exts:list[str] = ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']) -> "JFits":
        """
        Combine multiple segment files into a single FITS file by averaging the data.
        
        Parameters:
        -----------
        filepaths: list of str
            List of filepaths to the segment FITS files to be combined.
            
        Notes:
        ------
        - All files must correspond to the same observation ID and target. Oterwise it doesn't make sense to combine them.
        - The combination is done by weighted averaging based on the integration counts of each segment (or observation).
        """
        
        assert all([os.path.isfile(fp) for fp in filepaths]), "One or more files do not exist."
        if len(filepaths) == 1:
            Message("Only one file provided, no combination needed.", "?")
            return JFits(filepaths[0], convert2jy=False, fillnans=False)
        assert len(filepaths) > 1, "At least two files are required to combine segments."
        assert all([fp.endswith("_cal.fits") for fp in filepaths]), "All files must be calibrated files ending with '_cal.fits'."
        
        # 1. Load all files
        jfits_list = [JFits(fp, convert2jy=False, fillnans=False) for fp in filepaths]
        
        # 2. Check that same observation
        obs_ids = [jf.unique_observation_id for jf in jfits_list]
        if not len(set(obs_ids)) == 1:
            Message("Carefull, segments do not all correspond to the same observation ID!", "!")
        target_names = [jf.target for jf in jfits_list]
        if not len(set(target_names)) == 1:
            Message("Carefull, segments do not all correspond to the same target!", "!")
            
        # 3. Create a result file (let's re-open the first one and put everything inside)
        result_jfits = JFits(filepaths[0], convert2jy=False, fillnans=False)
        
        # 4. Define weights from integration counts
        integration_counts = np.array([jf.integration_count for jf in jfits_list])
        weights = integration_counts / np.sum(integration_counts)
        
        for ext in data_exts:
            if not all([ext in jf.hdul for jf in jfits_list]):
                Message(f"Extension '{ext}' not found in FITS file, cannot combine segments properly.", "!")
                continue
            combined_data = np.zeros_like(result_jfits.hdul[ext].data)
            for jf, w in zip(jfits_list, weights):
                assert jf.hdul[ext].data.shape == result_jfits.hdul[ext].data.shape, \
                    f"Data shape mismatch in extension '{ext}': {jf.hdul[ext].data.shape} vs {result_jfits.hdul[ext].data.shape}"
                if "VAR" in ext:
                    combined_data += jf.hdul[ext].data * (w ** 2)  # variance adds, so we square the weight
                elif ext == 'ERR':
                    combined_data += (jf.hdul[ext].data ** 2) * (w ** 2)  # variance adds, so we square the std and weight
                else:
                    if ext == 'DQ':
                        # take maximum DQ flag (worst case)
                        combined_data = np.maximum(combined_data, jf.hdul[ext].data)
                    else:
                        combined_data += jf.hdul[ext].data * w # this is 'SCI' => mean, same for DQ
            if ext == 'ERR':
                result_jfits.hdul[ext].data = np.sqrt(combined_data)
            else:
                result_jfits.hdul[ext].data = combined_data
        
        
        # update segment info in header
        result_jfits.hdul[0].header['EXSEGTOT'] = 1
        result_jfits.hdul[0].header['EXSEGNUM'] = 1
        # update intstar tand end
        result_jfits.hdul[0].header['INTSTART'] = 1
        result_jfits.hdul[0].header['INTEND'] = sum(integration_counts)
        return result_jfits
    
    
    @staticmethod
    def concatenate_segments(
        filepaths: list,
        data_exts: list[str] = ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
    ) -> "JFits":
        """
        Concatenate multiple segment files into a single FITS file by stacking
        integrations along the first axis (time / integration axis).

        This is intended for calints / rateints products, where data arrays are 3D:
        (nints, ny, nx).

        Parameters:
        -----------
        filepaths: list of str
            List of filepaths to the segment FITS files to be concatenated.

        Notes:
        ------
        - All files must correspond to the same observation ID and target.
        - No averaging is performed: integrations are appended sequentially.
        """

        if isinstance(filepaths[0], str):
            assert all([os.path.isfile(fp) for fp in filepaths]), \
                "One or more files do not exist."
            if len(filepaths) == 1:
                Message("Only one file provided, no concatenation needed.", "?")
                return JFits(filepaths[0], convert2jy=False, fillnans=False)
        
            
            assert len(filepaths) > 1, \
                "At least two files are required to concatenate segments."
            assert all([fp.endswith(("_calints.fits", "_rateints.fits")) for fp in filepaths]), \
                "All files must be calints or rateints FITS files."

            # 1. Load all files
            jfits_list = [JFits(fp, convert2jy=False, fillnans=False) for fp in filepaths]
        else:
            assert isinstance(filepaths[0], JFits), "Files must either be stirngs (filepaths) or JFits objects."
            jfits_list = filepaths    
        
        # sort by segment index
        jfits_list.sort(key=lambda jf: jf.segment_index)

        # 2. Check that same observation
        obs_ids = [jf.unique_observation_id for jf in jfits_list]
        if not len(set(obs_ids)) == 1:
            Message("Careful, segments do not all correspond to the same observation ID!", "!")

        target_names = [jf.target for jf in jfits_list]
        if not len(set(target_names)) == 1:
            Message("Careful, segments do not all correspond to the same target!", "!")

        # 3. Create a result file (clone first one)
        result_jfits = JFits(filepaths[0], convert2jy=False, fillnans=False) if isinstance(filepaths[0], str) else jfits_list[0].copy()

        # 4. Concatenate data extensions
        for ext in data_exts:
            if not all([ext in jf.hdul for jf in jfits_list]):
                Message(
                    f"Extension '{ext}' not found in FITS file, cannot concatenate segments properly.",
                    "!"
                )
                continue

            # Collect data arrays
            data_list = [jf.hdul[ext].data for jf in jfits_list]

            # Sanity checks: must be 3D and spatially compatible
            shapes = [d.shape for d in data_list]
            if not all(len(s) == 3 for s in shapes):
                raise ValueError(
                    f"Extension '{ext}' is not 3D in all files (expected calints/rateints)."
                )

            spatial_shapes = [(s[1], s[2]) for s in shapes]
            if not len(set(spatial_shapes)) == 1:
                raise ValueError(
                    f"Spatial shape mismatch in extension '{ext}': {spatial_shapes}"
                )

            # Concatenate along integration axis
            result_jfits.hdul[ext].data = np.concatenate(data_list, axis=0)

        # 5. Update segment / integration info in header
        total_nints = sum([jf.hdul['SCI'].data.shape[0] for jf in jfits_list])

        result_jfits.hdul[0].header['EXSEGTOT'] = 1
        result_jfits.hdul[0].header['EXSEGNUM'] = 1
        result_jfits.hdul[0].header['INTSTART'] = 1
        result_jfits.hdul[0].header['INTEND'] = total_nints

        return result_jfits
    
    def collapsed(
            self,
            data_exts: list[str] = ['SCI', 'ERR', 'VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT', 'DQ']
        ) -> "JFits":
        """
        Collapse a calints / rateints product into a single 2D image by
        averaging over integrations.

        This converts all 3D data extensions (nints, ny, nx) into 2D
        images (ny, nx), with proper uncertainty propagation.
        """

        self = self.copy()  # work on a copy to avoid modifying the original

        # Determine number of integrations from SCI
        if 'SCI' not in self.hdul:
            raise RuntimeError("SCI extension not found, cannot collapse integrations.")

        sci = self.hdul['SCI'].data
        if sci.ndim != 3:
            raise RuntimeError("collapse() can only be applied to 3D calints/rateints data.")

        nints = sci.shape[0]

        for ext in data_exts:
            if ext not in self.hdul:
                Message(f"Extension '{ext}' not found, skipping.", "!")
                continue

            data = self.hdul[ext].data

            if data.ndim != 3:
                raise ValueError(
                    f"Extension '{ext}' is not 3D (shape={data.shape}), cannot collapse."
                )

            if ext == 'SCI':
                # Mean over integrations
                self.hdul[ext].data = np.mean(data, axis=0)
            
            elif ext == "DQ":
                # DQ: add 
                self.hdul[ext].data = np.sum(data, axis=0)

            elif ext.startswith('VAR'):
                # Variance of the mean: sum(var_i) / N^2
                self.hdul[ext].data = np.sum(data, axis=0) / (nints ** 2)

            elif ext == 'ERR':
                # ERR -> variance -> propagate -> back to std
                var = np.sum(data ** 2, axis=0) / (nints ** 2)
                self.hdul[ext].data = np.sqrt(var)

        return self # is not self, but a copy of self actually




    # ------------------- #
    # !-- Propagation --! #
    # ------------------- #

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
            result.hdul['DQ'].data = np.maximum(self.hdul['DQ'].data, other.hdul['DQ'].data)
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
    
    __rmul__ = __mul__  # support scalar * JFits
    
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
        err_data = np.zeros_like(min_data)
        for i in range(min_data.shape[0]):
            for j in range(min_data.shape[1]):
                # Find which JFits had the minimum value at (i, j)
                for jf in jfits_list:
                    if jf.data[i, j] == min_data[i, j]:
                        err_data[i, j] = jf.data_error[i, j]
                        break
        result.hdul['ERR'].data = err_data
        
        # Update variances similarly
        for ext in ['VAR_POISSON', 'VAR_RNOISE', 'VAR_FLAT']:
            if ext in result.hdul:
                var_data = np.zeros_like(min_data)
                for i in range(min_data.shape[0]):
                    for j in range(min_data.shape[1]):
                        for jf in jfits_list:
                            if jf.data[i, j] == min_data[i, j]:
                                var_data[i, j] = jf.hdul[ext].data[i, j]
                                break
                result.hdul[ext].data = var_data
        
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