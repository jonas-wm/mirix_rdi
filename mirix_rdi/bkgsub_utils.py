
import numpy as np
from oakley import Message
from .fft_utils import shift_image, rotate_image, align_image, apply_rdi
from .plot_utils import get_xy_arcsec
from typing import Literal
import pywt



def remove_background(image_array2d:np.ndarray, radial_percentile = 0.9) -> np.ndarray:
    """
    Remove background from an image by subtracting the median value of the corners (or outside region of the image). The image must be initially centered.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array representing the image.
    radial_percentile : float, optional
        Percentile of the image size to define the corner size, by default 0.9.

    Returns
    -------
    np.ndarray
        Background-subtracted image as a 2D array.
    """
    # 1. Compute radial distance in each pixel
    XX, YY = get_xy_arcsec(image_array2d, pixel2arcsec=1.0, meshgrid=True)
    RR = np.sqrt(XX**2 + YY**2)
    
    # 2. Select only 90th percentile
    mask = RR >= np.quantile(RR, radial_percentile)
    
    # 3. Compute background through histogram
    pixels = image_array2d[mask].flatten()
    background_level = np.nanquantile(pixels, 0.5)

    return image_array2d - background_level


def remove_background_2dquantiles(image_array2d:np.ndarray, quantile:float = 0.5) -> np.ndarray:
    """
    Remove background from an image by subtracting the specified quantile along both axes.
    """
    bkg1 = np.nanquantile(image_array2d, quantile, axis=0)
    image_array2d = image_array2d - bkg1[np.newaxis, :]
    bkg2 =  np.nanquantile(image_array2d, quantile, axis=1)
    bkgsub_image = image_array2d - bkg2[:, np.newaxis]
    return bkgsub_image
    
     

def remove_detector_artifacts(reference_image2d:np.ndarray, science_image2d:np.ndarray = None) -> np.ndarray:
    """
    Estimates background related to detector artifacts by looking at RDI residuals.
    
    Parameters
    ----------
    reference_image2d : np.ndarray
        2D array representing the reference image, for which we want to remove detector artifacts.
    science_image2d : np.ndarray
        2D array representing the science image.
    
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
    ref_bkgsub = remove_background(reference_image2d)
    if science_image2d is not None:
        sci_bkgsub = remove_background(science_image2d)
    
        # 2. Align science to reference
        science_aligned = align_image(sci_bkgsub, ref_bkgsub)
        
        # 3. Apply RDI of reference by science
        residuals = apply_rdi(ref_bkgsub, science_aligned)
    else:
        residuals = ref_bkgsub
    
    # 4. Fit linear model to residuals
    X, Y = get_xy_arcsec(residuals, pixel2arcsec=1.0, meshgrid=True)
    A = np.vstack([X.flatten(), Y.flatten(), np.ones_like(X.flatten())]).T # ax + by + c
    b = residuals.flatten()
    coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    linear_model = (coeffs[0] * X + coeffs[1] * Y + coeffs[2]).reshape(residuals.shape)
    residuals_linearfit = residuals - linear_model
    
    # 5. Fit column+row median to residuals
    residuals_quantilesub = remove_background_2dquantiles(residuals_linearfit, quantile=0.5)
    residuals_quantilesub = remove_background(residuals_quantilesub) # avoid offset due to star contribution
    
    # 6. Get background back
    bkg = residuals - residuals_quantilesub
    return reference_image2d - bkg



if __name__ == "__main__":
    from .psf_utils import get_psf
    from .plot_utils import plot_image2d

    n_photons = 1e3
    psf = get_psf("F1500W") * n_photons # ten thousand photons
    bkg_level = n_photons * 0.01 # 1% of star flux

    image = np.random.poisson(psf + bkg_level)
    bkgsub_image = remove_background(image)

    background_level_estimate = np.median(image - bkgsub_image)
    Message("Estimated background level:").list({
        "Injected background level": bkg_level,
        "Estimated background level": background_level_estimate,
        "Relative error": (background_level_estimate - bkg_level) / bkg_level
    })

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plot_image2d(image)
    plt.title("Original Image with Background")
    plt.subplot(1, 2, 2)
    plot_image2d(bkgsub_image)
    plt.title("Background Subtracted Image")
    plt.show()



    