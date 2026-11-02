
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import copy
from oplanet import SFilter
from .psf_utils import get_psf
from .snr_utils_old import get_radial_profile
from .fft_utils import apply_rdi

class DetlimShaper:

    a_exponent = 1.0 # speckle region scales with flux
    b_exponent = 0.5 # background region scales with sqrt(n_electrons)

    def __init__(
        self,
        r: np.ndarray,
        detlim: np.ndarray,
        filter: str,
        stellar_flux: float = None,
        exposure_time: float = None,
        background_level: float = None
    ):
        """
        Defines all necessary information to be able to extrapolate a detection limit curve
        to a different target, exposure time, filter and background level.

        Parameters
        ----------
        r : np.ndarray
            Separation values (expected in arcseconds).
        detlim : np.ndarray
            Detection limit values (expected in Jy).
        filter : str
            Filter used for the observation (e.g., "F1500W" or "JWST/MIRI.F1500W").
            Must be a valid JWST filter. Only supported for MIR filters for now.
        stellar_flux : float
            Stellar flux of the target (expected in Jy).
        exposure_time : float
            Exposure time of the observation (expected in seconds).        
        background_level : float
            Background level of the observation (expected in Jy).

        Notes
        -----
        You can actually use any unit you want, just be consistent, ratios will be computed internally
        and these ratios need to be unitless.

        2D maps can be passed in as well. 

        If inputs are passed as None, the corresponding extrapolation will be skipped. THis
        is however not recommended. Negative or zero values will be treated as None.
        """
        # 1. Check inputs
        assert isinstance(r, np.ndarray), "r must be a numpy array."
        assert isinstance(detlim, np.ndarray), "detlim must be a numpy array."
        assert r.shape == detlim.shape, "r and detlim must have the same shape."

        assert np.all(r >= 0), "All separation values must be non negative."
        assert np.all(detlim > 0), "All detection limit values must be strickly positive."

        if background_level is not None and background_level <= 0:
            background_level = None
        if stellar_flux is not None and stellar_flux <= 0:
            stellar_flux = None
        if exposure_time is not None and exposure_time <= 0:
            exposure_time = None
        # 2. Parse inputs
        self.r, self.detlim = self._parse(r, detlim)

        # 3. Store other parameters
        self.stellar_flux = stellar_flux
        self.exposure_time = exposure_time
        self.filter = SFilter(filter)
        self.background_level = background_level

        # 4. Initialize the PSF
        self._psf_r, self._psf_profile = self._get_psf_shaper(self.filter)

        # 5. Fit the shape
        self.a, self.b = self.fit_shape()


    # --------------------- #
    # !-- Input Parsing --! #
    # --------------------- #

    def _parse(self, r: np.ndarray, detlim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Removes NaN values and sorts the input arrays by separation.
        Saves metadata for later un-parsing.
        """
        # 1. Flatten
        self._input_shape = r.shape
        r = r.flatten()
        detlim = detlim.flatten()

        # 2. Remove NaNs
        self._nan_mask = np.isnan(r) | np.isnan(detlim)
        r = r[~self._nan_mask]
        detlim = detlim[~self._nan_mask]

        # 3. Find r that is zero
        self._r_zero_mask = r == 0
        r[self._r_zero_mask] = np.nanmin(r[~self._r_zero_mask]) * 0.5

        # 4. Sort by r
        self._sort_idx = np.argsort(r)
        r = r[self._sort_idx]
        detlim = detlim[self._sort_idx]

        return r, detlim

    def _unparse(self, r: np.ndarray, detlim: np.ndarray) -> np.ndarray:
        """
        Un-parses the input arrays by re-inserting NaN values and unsorting.
        """
        # 1. Unsort
        unsort_idx = np.argsort(self._sort_idx)
        r = r[unsort_idx]
        detlim = detlim[unsort_idx]

        # 2. Reinsert NaNs
        r_full = np.full(self._input_shape, np.nan)
        detlim_full = np.full(self._input_shape, np.nan)
        r_full[~self._nan_mask.reshape(self._input_shape)] = r
        detlim_full[~self._nan_mask.reshape(self._input_shape)] = detlim

        return r_full, detlim_full


    # ------------------- #
    # !-- PSF profile --! #
    # ------------------- #

    @staticmethod
    def _get_psf_shaper(filter: SFilter) -> tuple[np.ndarray, np.ndarray]:
        # 1. Get PSF normalization (to match photometry)
        psf_normalization = get_psf(
            filter=filter.name,
            _remove_coronagraphic_mask = True # yes we actually want this
        )

        # 2. For coronagraphy, measure the std between two PSFs with some wavefront errors
        if filter.name.endswith("C"):
            psf1 = get_psf(filter.name, _remove_coronagraphic_mask=False, date="2023-01-01")
            psf2 = get_psf(filter.name, _remove_coronagraphic_mask=False, date="2023-01-10")
            # normalize
            psf1 /= np.sum(psf_normalization)
            psf2 /= np.sum(psf_normalization)
            psf_residuals = apply_rdi(psf1, psf2)

            r, psf_profile = get_radial_profile(psf_residuals, aggregate_func=np.std) # this makes sense, and reproduces observed profile well!

        # 3. For the imager, sometihng simply proportional to PSF flux is enough (noise comes from pixels more than speckles)
        else:
            assert filter.name.endswith("W"), "MIRI filter must be either a "
            psf = get_psf(filter=filter.name)
            # normalize
            psf /= np.sum(psf_normalization)
            r, psf_profile = get_radial_profile(psf, aggregate_func=np.nanmedian)

        # 4. Interpolate on the input r values, constant values left and right
        #self.psf_profile = np.interp(
        #    self.r, r, psf_profile, left=psf_profile[0], right=psf_profile[-1]
        #)

        # 5. Replace the PSF profile by a powerlaw
        
        def powerlaw(r, alpha, beta):
            return alpha * r**beta
        popt, _ = curve_fit(
            powerlaw,
            r[r>0],
            psf_profile[r>0],
            p0=(np.max(psf_profile), -2)
        )
        psf_profile = powerlaw(r[r>0], *popt)
        
        
        return r[r>0], psf_profile


    # ------------------------ #
    # !-- Parametric Shape --! #
    # ------------------------ #

    def shaper(self, psf_profile: np.ndarray, a: float, b: float) -> np.ndarray:
        speckle_noise = a * psf_profile
        background_noise = b * np.ones_like(psf_profile)
        return np.sqrt(speckle_noise**2 + background_noise**2)

    def fit_shape(self) -> tuple[float, float]:
        psf_profile = np.interp(
            self.r, self._psf_r, self._psf_profile, left=self._psf_profile[0], right=self._psf_profile[-1]
        )
        popt, _ = curve_fit(
            self.shaper,
            psf_profile,
            self.detlim,
            p0=(np.max(self.detlim) / np.max(psf_profile), np.nanmedian(self.detlim)),
        )

        return popt[0], popt[1]

    def get_shape(self) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.fit_shape()
        psf_profile = np.interp(
            self.r, self._psf_r, self._psf_profile, left=self._psf_profile[0], right=self._psf_profile[-1]
        )
        return self.r, self.shaper(psf_profile, a, b)


    # --------------------- #
    # !-- Extrapolation --! #
    # --------------------- #

    def extrapolate(
        self,
        filter: str,
        stellar_flux: float = None,
        exposure_time: float = None,
        background_level: float = None,
        show: bool = True
    ):
        """
        Extrapolates the detection limit curve to a new target, exposure time, filter and background level,
        on a given set of separation values.
        """
        a_factor = 1
        b_factor = 1

        if filter is None:
            filter = self.filter
        else:
            filter = SFilter(filter)
        filter:SFilter

        # 1. Stellar flux multiplicative factor
        if stellar_flux is not None and self.stellar_flux is not None:
            a_factor *= (stellar_flux / self.stellar_flux) ** self.a_exponent # speckle noise scales with flux

        if background_level is None or self.background_level is None:
            background_level = 1
            background_level_ref = 1 # no scaling here
        else:
            background_level_ref = self.background_level
        if exposure_time is None or self.exposure_time is None:
            exposure_time = 1
            exposure_time_ref = 1 # no scaling here
        else:
            exposure_time_ref = self.exposure_time

        # 2. Get number of photons for both (electrons actually)
        throughput_ref = self.filter.get_nphotons(
            flux = 1, exposure_time = 1
        )
        throughput = filter.get_nphotons(
            flux = 1, exposure_time = 1
        )
        b_factor *= (
            background_level / background_level_ref
        )**self.b_exponent * (
            throughput / throughput_ref
        ) ** (self.b_exponent - 1) * (
            exposure_time / exposure_time_ref
        ) ** (self.b_exponent - 1)

        # 4. Get the extrapolated shape
        a_extrapolated = self.a * a_factor
        b_extrapolated = self.b * b_factor

        # 5. Get the new PSF profile for the new filter
        if filter.id != self.filter.id:
            psf_r, psf_profile = self._get_psf_shaper(filter)
        else:
            psf_r, psf_profile = self._psf_r, self._psf_profile

        r = self.r # same separations as input
        psf_profile = np.interp(
            r, psf_r, psf_profile, left=psf_profile[0], right=psf_profile[-1]
        )

        r, shape = self.get_shape()
        new_shape = self.shaper(psf_profile, a_extrapolated, b_extrapolated)

        # 6. Squish the deltim and shape according to wavelength
        if filter.id != self.filter.id:
            wl_ratio = filter.wl_central / self.filter.wl_central
            r_new = r * wl_ratio
            shape_squished = np.interp(
                r, r_new, shape, left=shape[0], right=shape[-1]
            )
            detlim_squished = np.interp(
                r, r_new, self.detlim, left=self.detlim[0], right=self.detlim[-1]
            )
        else:
            shape_squished = shape
            detlim_squished = self.detlim
        detlim_extrapolated = detlim_squished * (new_shape / shape_squished)

        if show:
            self.plot(
                r, shape, new_shape, detlim_extrapolated
            )

        r, detlim_extrapolated = self._unparse(r, detlim_extrapolated)

        return r, detlim_extrapolated
        

    # ------------ #
    # !-- Plot --! #
    # ------------ #

    def plot(
        self, r: np.ndarray, shape: np.ndarray, new_shape: np.ndarray, detlim_extrapolated: np.ndarray
    ):
        """
        Plots the extrapolation process.
        """

        plt.figure(figsize=(15, 7))
        plt.subplot(1, 3, 1)
        plt.title("Input detection limit")
        plt.plot(self.r, self.detlim, label="Input detection limit", color="gray")
        plt.plot(r, shape, label="Fitted shape", color="darkblue")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection limit [Jy]")
        plt.xscale("log")
        plt.yscale("log")
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.title("Extrapolated shape")
        plt.plot(r, shape, label="Fitted shape", color="darkblue")
        plt.plot(r, new_shape, label="Extrapolated shape", color="red") 
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection limit [Jy]")
        plt.xscale("log")
        plt.yscale("log")
        plt.legend()

        plt.subplot(1, 3, 3)
        plt.title("Extrapolated detection limit")
        plt.plot(r, detlim_extrapolated, label="Extrapolated detection limit", color="gray")
        plt.plot(r, new_shape, label="Extrapolated shape", color="red")
        plt.xlabel("Separation [arcsec]")
        plt.ylabel("Detection limit [Jy]")
        plt.xscale("log")
        plt.yscale("log")
        plt.legend()

        plt.tight_layout()
        plt.show()



def extrapolate_detlim(
    r: np.ndarray,
    detlim: np.ndarray,
    input_filter: str,
    input_stellar_flux: float,
    input_exposure_time: float,
    input_background_level: float,
    output_filter: str = None,
    output_stellar_flux: float = None,
    output_exposure_time: float = None,
    output_background_level: float = None,
    show: bool = False
):
    """
    Extrapolates detection limits to a different observational setup, defined by a stellar flux, and exposure time,
    a filter, a background level.

    Parameters
    ----------
    stellar_flux_jy : float, optional
        The flux in Jy of the star(s) in the specified filter(s).
    exposure_time_s : float, optional
        The exposure time in seconds for the observations.
    filter : str, optional
        The filter to use for the observations.
    background_level_jy : float, optional
        The background level in Jy for the observations.
    show : bool, optional
        Whether to show the extrapolation process in a plot. Default is False.

    Returns
    -------
    r : np.ndarray
        The separation values (in arcseconds) for the extrapolated detection limits.
    detlim_extrapolated : np.ndarray
        The extrapolated detection limits (in Jy) for the specified observational setup.

    Notes
    -----
    The extrapolation works as follows. It is assumed that the detection limits can
    be split into two regions. A photon noise dominated (flat) background and a 
    speckle (or sometihng else but proportional to flux instead of sqrt(flux)) dominated
    region, with the shape of a PSF.

    The stellar flux dictates the speckle dominated region, which scales linearly with the
    stellar flux.

    The exposure time dictates the background dominated region, which scales with the square
    root of the exposure time (higher exposure time, lower background noise).

    The filter dictates two things: the extent of the speckle dominated region (which scales
    with the wavelength) and the photon noise level in the background limited region (as the 
    filter width sets the number of electrons, and the square root of that set the photon noise).
    Finally, the narrower PSF leads to a more concetrated flux, and hence a higher flux per pixel.

    The background level dictates the photon noise level in the background limited region, which
    scales with the square root of the background level.
    """

    shaper = DetlimShaper(
        r=r,
        detlim=detlim,
        filter=input_filter,
        stellar_flux=input_stellar_flux,
        exposure_time=input_exposure_time,
        background_level=input_background_level
    )

    r, detlim_extrapolated = shaper.extrapolate(
        filter=output_filter,
        stellar_flux=output_stellar_flux,
        exposure_time=output_exposure_time,
        background_level=output_background_level,
        show=show
    )

    return r, detlim_extrapolated
    




        
        

