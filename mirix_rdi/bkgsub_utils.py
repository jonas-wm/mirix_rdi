
import numpy as np
from oakley import Message
from .fft_utils import shift_image, rotate_image, align_image, apply_rdi, crop_to
from .decorators import check_imports
from oplanet import SFilter, get_star_coords
import datetime
from .conversion_utils import convert_jy_to_wm2m, convert_Mjysr_to_jypxl
from .rgrid import RGrid

# ----------------------- #
# !-- Bkg Subtraction --! #
# ----------------------- #

def remove_background(image_array2d:np.ndarray, radial_percentile = 0.9) -> np.ndarray:
    """
    Remove background from an image by subtracting the median value of the corners (or outside region of the image). The image must be initially centered.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. Can be applied to a batch of images.
    radial_percentile : float, optional
        Percentile of the image size to define the corner size, by default 0.9.

    Returns
    -------
    np.ndarray
        Background-subtracted image as a 2D array.
    """
    # 1. Compute radial distance in each pixel
    RR = RGrid.from_image(image_array2d).rr
    
    # 2. Select only 90th percentile
    mask = RR >= np.quantile(RR, radial_percentile)
    
    # 3. Compute background through histogram
    original_shape = image_array2d.shape
    image_array2d = image_array2d.reshape(-1, *original_shape[-2:]) # add batch dim
    pixels = image_array2d[:, mask].reshape(image_array2d.shape[0], -1) # select only corner pixels
    background_level = np.nanquantile(pixels, 0.5, axis=-1) # compute median of corner pixels
    output_image = image_array2d - background_level.reshape(-1, 1, 1) # subtract background and reshape for broadcasting
    output_image = output_image.reshape(original_shape) # reshape back to original shape
    return output_image


def remove_background_2dquantiles(image_array2d:np.ndarray, quantile:float = 0.5) -> np.ndarray:
    """
    Remove background from an image by subtracting the specified quantile along both axes.
    """
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bkg1 = np.nanquantile(image_array2d, quantile, axis=0)
        image_array2d = image_array2d - bkg1[np.newaxis, :]
        bkg2 =  np.nanquantile(image_array2d, quantile, axis=1)
        bkgsub_image = image_array2d - bkg2[:, np.newaxis]
    return bkgsub_image

def remove_background_poly(image_array2d:np.ndarray, degree:int = 3) -> np.ndarray:
    """
    Subtracts a 2D polynomial fit to the image to remove background.
    """
    assert degree >= 0, "Degree must be a non-negative integer."
    assert image_array2d.ndim == 2, "Input image must be a 2D array."
    
    # 1. Discard NaN values for the fit
    mask = ~np.isnan(image_array2d)
    Z = image_array2d[mask] # shape (N,) with N = sum(mask)
    
    # 2. Build coordinate grid
    rgrid = RGrid.from_image(image_array2d)
    X_full, Y_full = rgrid.xx/np.max(rgrid.xx), rgrid.yy/np.max(rgrid.yy) # normalize coordinates to [-1, 1]
    X, Y = X_full[mask], Y_full[mask] # shape (N,)
    
    # 3. Build the design matrix for the polynomial fit
    powers = [(i, j) for i in range(degree+1) for j in range(degree+1) if i + j <= degree]
    A = np.vstack([X**i * Y**j for i, j in powers]).T # shape (N, M) with M = number of polynomial terms
    coeffs, _, _, _ = np.linalg.lstsq(A, Z, rcond=None) # shape (M,)
    
    # 4. Evaluate the polynomial model on the original grid
    X, Y = rgrid.xx, rgrid.yy # shape (H, W)
    poly_model = np.sum([coeffs[k] * X_full**i * Y_full**j for k, (i, j) in enumerate(powers)], axis=0) # shape (H, W)
    return image_array2d - poly_model

def remove_medians_rot(image_array2d: np.ndarray, angle_deg: float = -33) -> np.ndarray:
    """
    Removes the median along an oblique axis by rotating the image (with function `rotate_image`),
    computing the median along the horizontal axis, and rotating back. This is useful as some
    MIRI observations sometimes have some reflection artifacts that produces big sinusoidal
    oscillations along a diagonal axis. This function manages to remove them.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image.
    angle_deg : float, optional
        Angle in degrees to rotate the image for median subtraction, by default -33.
    """
    # 1. Rotate the image
    rotated_image = rotate_image(image_array2d, angle_deg, keep_shape=False, fill_value=0)

    # 2. Take the median
    rotated_median_image = np.nanmedian(rotated_image, axis=1, keepdims=True).repeat(rotated_image.shape[1], axis=1)
    if np.any(np.isnan(rotated_median_image)):
        rotated_median_image = crop_to(rotated_median_image, np.array(rotated_median_image.shape[-2:])-2)

    # 3. Rotate back
    unrotated_median_image = rotate_image(rotated_median_image, -angle_deg, keep_shape=False, fill_value=0)

    # 4. Crop to original shape
    unrotated_median_image = crop_to(unrotated_median_image, image_array2d.shape[-2:])
    # 5. Subtract and return
    return image_array2d - unrotated_median_image
    


# -------------------- #
# !-- Median Stuff --! #
# -------------------- #
     

def remove_detector_artifacts(residuals:np.ndarray) -> np.ndarray:
    """
    Estimates background related to detector artifacts by looking at RDI residuals.
    
    Parameters
    ----------
    reference_image2d : np.ndarray
        2D array representing the reference image, for which we want to remove detector artifacts.

    
    Returns
    -------
    np.ndarray
        Reference image with detector-related background removed.
        
    Notes
    -----
    This method is still quite aggressive, be careful with it. Two fits are performed to 
    remove the background. First, a linear fit is performed to remove large-scale gradients.
    Then, a column+row median fit is performed to remove any remaining detector artifacts.
    """    
    
    # 1. Subtract background from both images
    residuals = remove_background(residuals)
    
    # 2. Subtract linear fit to remove large-scale gradients
    residuals = remove_background_poly(residuals, degree=1)
    
    # 2. Fit row+column medians to residuals
    residuals = remove_background_2dquantiles(residuals, quantile=0.5)
    residuals = remove_background(residuals) #probably not necessary
    
    return residuals


def apply_parity_flat(image2d:np.ndarray) -> np.ndarray:
    """
    Applies a flat correction by measuring the gain of 4 groups of pixels:
    - Even rows, even columns
    - Even rows, odd columns
    - Odd rows, even columns
    - Odd rows, odd columns
    
    Parameters
    ----------
    image2d : np.ndarray
        2D array representing the image to correct. Mustn't be bakcground subtracted! Must
        contain only positive values.

    Returns
    -------
    np.ndarray
        Flat-corrected image.
    """
    assert image2d.ndim == 2, "Input image must be a 2D array."
    assert np.sum(image2d < 0) == 0, "Input image must contain only non-negative values."

    # 1. Get row and column indices
    rgrid = RGrid.from_image(image2d)
    row_indices = np.round(rgrid.to_pixel().yy + (rgrid.Ny - 1)/2).astype(int)
    column_indices = np.round(rgrid.to_pixel().xx + (rgrid.Nx - 1)/2).astype(int)

    mask00 = (column_indices % 2 == 0) & (row_indices % 2 == 0)
    mask01 = (column_indices % 2 == 0) & (row_indices % 2 == 1)
    mask10 = (column_indices % 2 == 1) & (row_indices % 2 == 0)
    mask11 = (column_indices % 2 == 1) & (row_indices % 2 == 1)
    
    # 2. Create shifted versions of the image
    shifts = [(i, j) for i in range(-1, 2) for j in range(-1, 2) if (i,j) != (0,0)]
    shifted_images = [
        np.roll(image2d, shift=(i,j), axis=(-2, -1))
        for i,j in shifts
    ]
    
    # 3. Measure gain to neighbours
    neighbor_means = np.nanmean(np.array(shifted_images), axis=0)
    gain_to_neighbor_map = image2d / neighbor_means
    gtn00 = np.nanmedian(gain_to_neighbor_map[mask00])
    gtn01 = np.nanmedian(gain_to_neighbor_map[mask01])
    gtn10 = np.nanmedian(gain_to_neighbor_map[mask10])
    gtn11 = np.nanmedian(gain_to_neighbor_map[mask11])
    
    # 4. Deduce flat correction factors
    M = np.array([
        [- 4 / np.nanmedian(gtn00), 1, 1, 2],
        [1, - 4 / np.nanmedian(gtn01), 2, 1],
        [1, 2, - 4 / np.nanmedian(gtn10), 1],
        [2, 1, 1, - 4 / np.nanmedian(gtn11)]
    ])
    u, s, vh = np.linalg.svd(M)
    v = vh[-1]
    v = 4 * v / np.sum(v)
    
    # 5. Apply flat correction
    flat_corrected_image = np.zeros_like(image2d)
    flat_corrected_image[mask00] = image2d[mask00] / v[0]
    flat_corrected_image[mask01] = image2d[mask01] / v[1]
    flat_corrected_image[mask10] = image2d[mask10] / v[2]
    flat_corrected_image[mask11] = image2d[mask11] / v[3]
    
    return flat_corrected_image
    


# ------------------------ #
# !-- JWST backgrounds --! #
# ------------------------ #

@check_imports("jwst_backgrounds")
def get_jwst_background(
    star_name:str,
    date:str|int,
    filter:str
):
    """
    Get the background flux at a given location (the location of the star is retrieved)
    at a given observation date and filter wavelength.
    
    Parameters
    ----------
    star_name : str
        Name of the star to get the coordinates for.
    filter :  str
        Filter name (str). Must be a valid MIRI filter name.
    date : str or int
        Observation date as a string (YYYY-MM-DD) or day of year (int).
    
    Returns
    -------
    float
        Total background flux in Jy at the given wavelength and date.
    """

    # 1. Handle Parameters
    # 1a. Parse star
    ra, dec = get_star_coords(star_name)
    assert ra is not None and dec is not None, f"Could not find coordinates for star '{star_name}'."

    # 1b. Parse wavelength
    sfilter = SFilter(filter, "JWST")
    wavelength = sfilter.wl_central
    
    # 1c. Parse date
    if isinstance(date, str):
        date_obj = datetime.datetime.strptime(date, "%Y-%m-%d")
        day_of_year = date_obj.timetuple().tm_yday # convert to day of year
    else:
        assert isinstance(date, int), "date must be a string (YYYY-MM-DD) or an integer (day of year)."
        day_of_year = date
    
    # 2. Get background
    from jwst_backgrounds import jbt
    bkg = jbt.background(
        ra, dec, wavelength * 1e6 # convert to um
    )
    bkg_obs_mask = bkg.bkg_data['calendar'] == day_of_year
    assert np.any(bkg_obs_mask), f"No background data available for day of year {day_of_year}. The date probably doesn't correspond to an observable date for this target."
    assert np.sum(bkg_obs_mask) == 1, f"Multiple background data entries found for day of year {day_of_year}. Should not be possible."
    
    # 3. Interpolation
    wave_array = bkg.bkg_data['wave_array']*1e-6
    total_bg = bkg.bkg_data['total_bg'][bkg_obs_mask, :][0]  # assuming only one matching day
    total_bg = convert_Mjysr_to_jypxl(total_bg) # convert from MJy/sr to Jy/pxl
    
    return sfilter.photometry(
        wave_array, total_bg, flux_type="nu" # Jy is Fnu
    )


# -------------------------- #
# !-- Photon Noise Stuff --! #
# -------------------------- #


def get_photon_noise(image_array2d:np.ndarray, filter:str, exposure_time:float) -> np.ndarray:
    """
    Estimates photon noise in an image with the filter profile 
    retireved from the SVO database, for the JWST.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image. In Jy (will be converted to W/m2/m internally).
    filter : str
        Filter name (str). Must be a valid MIRI filter name.
    exposure_time : float
        Exposure time in seconds.
        
    Returns
    -------
    np.ndarray
        2D array representing the photon noise in the image, in Jy.
    """

    # 1. Get filter profile
    sfilter = SFilter(filter, "JWST")

    # 2. Convert to W/m2/m
    flux_wm2m = convert_jy_to_wm2m(sfilter.wl_pivot, image_array2d)

    # 3. Get photon count
    N = sfilter.get_nphotons(
        flux_wm2m,
        A = 25.4, # m2, effective JWST collecting area
        exposure_time=exposure_time
    )

    # 4. Get photon noise
    photon_noise = np.sqrt(N)
    return image_array2d * (photon_noise / N) # convert back to Jy



if __name__ == "__main__":
    from .psf_utils import get_psf
    from oplanet import *

    Message.title("Real obs sim")

    # 1. Simulate the PSF
    psf = get_psf("F1500W")
    # 2. Get the flux level
    flux_jy = get_photometry_jy("LHS 1140", "F1500W")
    # 3. Get the background flux
    flux_bkg_jy = get_jwst_background("LHS 1140", "2023-12-01", "F1500W")
    # 4. Total flux
    total_flux_jy = psf * flux_jy + flux_bkg_jy
    # 5. Get noise level for 1 hour
    photon_noise = get_photon_noise(total_flux_jy, "F1500W", exposure_time=1)
    # 6. Simulate image
    image = np.random.normal(total_flux_jy, photon_noise)

    Message.title("Bkg sub test")
    bkgsub_image = remove_background(image)

    Message.title("Flux meas test")
    from .flux_measurement_utils import measure_flux
    measured_flux = measure_flux(bkgsub_image, "F1500W", center=True)


    background_level_estimate = np.median(image - bkgsub_image)
    Message("Estimated background level:").list({
        "Injected background level": flux_bkg_jy,
        "Estimated background level": background_level_estimate,
        "Relative error": (background_level_estimate - flux_bkg_jy) / flux_bkg_jy,
        "Injected flux": flux_jy,
        "Measured flux": measured_flux,
        "Relative error on flux": (measured_flux - flux_jy) / flux_jy
    })

    rgrid = RGrid.from_image(image)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    rgrid.plot(image)
    plt.title("Original Image with Background")
    plt.subplot(1, 2, 2)
    rgrid.plot(bkgsub_image)
    plt.title("Background Subtracted Image")
    plt.show()



    