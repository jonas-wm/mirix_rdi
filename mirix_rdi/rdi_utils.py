
from oakley import Message
import numpy as np
from .bkgsub_utils import remove_background
from .fft_utils import align_image, remove_bad_pixels, fill_nans_image, apply_rdi
from .decorators import check_imports

from scipy.optimize import lsq_linear

import numpy as np
from oakley import *
from .fft_utils import remove_bad_pixels, fill_nans_image, align_image, find_star_position
from .bkgsub_utils import remove_background

from typing import Literal



# ------------------- #
# !-- Params Save --! #
# ------------------- #

# we might want to get information about what brdi and mrdi did (best target index of coeffs for instance)
# let's save is here!
rdi_lastfit_params = {
    "brdi": {},
    "mrdi": {},
    "pca": {},
    "wrdi": {}
}

def get_rdi_lastfit_params(rdi_type:Literal['brdi', 'mrdi', 'pca', 'wrdi']) -> dict:
    """
    Last call of RDI fitting saved parameters here. Use this function to retrieve them.
    
    Parameters
    ----------
    rdi_type : Literal['brdi', 'mrdi', 'pca', 'wrdi']
        Type of RDI used.
    
    Returns
    -------
    dict
        Dictionary of the last fit parameters for the specified RDI type.
        
    Notes
    -----
    For each mode, different variables are available:
    - brdi: "best_loss", "best_reference_index" (you can find out which reference was used knowing 
    the inputted set of references)
    
    - mrdi: "coeffs" (array of coefficients for each reference + 2 for offset), "n_references" (useful to propagate errors)
    
    - pca: "n_components" (list of number of components used per mask), "knee_points" (list of knee points found per mask)
    If sharpness is 0 both are identical.
    """
    return rdi_lastfit_params.get(rdi_type, {})



# ----------------------- #
# !-- Multilinear RDI --! #
# ----------------------- #

    
    
def apply_mrdi(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    mask: np.ndarray = None,
    bounds: tuple = (0, np.inf),
    max_iter: int = 1000,
    verbose: Literal[0,1,2] = 0,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """
    Applies multilinear RDI to a science image given a list of reference images.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI. If a numpy array is provided, assumed to be a single reference image.
    mask : np.ndarray, optional
        A boolean mask to define the fitting region. If None, the full image is used.
    bounds : tuple, optional
        Bounds for the least squares fitting coefficients, by default (0, np.inf) (non-negative). Avoids introducinf a source from references.
    max_iter : int, optional
        Maximum number of iterations for the least squares fitting, by default 1000.
    tolerance : float, optional
        Tolerance for the least squares fitting, by default 1e-10. Decides when optimization stops.
    
    Returns
    -------
    rdi_image : np.ndarray
        The RDI-processed image. The best fit model can be obtained through `science_image - rdi_image`.
    """
    if isinstance(reference_images, np.ndarray):
        assert reference_images.shape == science_image.shape, "If reference_images is a numpy array (rdi with only one reference), it must have the same shape as the science image!"
        reference_images = [reference_images]
    assert isinstance(reference_images, list), "reference_images must be a list of images"
    assert len(reference_images) > 0, "At least one reference image must be provided!"
    
    assert all([img.shape == science_image.shape for img in reference_images]), "All images must have the same shape!"
    
    if mask is None:
        mask = np.ones_like(science_image, dtype=bool)
    assert mask.shape == science_image.shape, "Mask must have the same shape as the images!"
    if np.sum(mask) < 10:
        raise ValueError("Mask must contain at least 10 pixels!")
    
    # ----------------------- #
    # !-- Multilinear FIT --! #
    # ----------------------- #
    
    # 1. Prepare the fitting matrices
    y_fit = science_image.flatten() # shape (n_pixels,)
    y_fit_masked = y_fit[mask.flatten()]  # shape (n_pixels_in_mask,)
    A_fit = np.array([img.flatten() for img in reference_images]).T  # shape (n_pixels, n_references)
    A_fit = np.hstack([A_fit, np.ones((A_fit.shape[0], 1)), -np.ones((A_fit.shape[0], 1))]) # shape (n_pixels, n_references + 2) (allow positive and negative offset)
    A_fit_masked = A_fit[mask.flatten(), :]  # shape (n_pixels_in_mask, n_references + 2)
    
    # 2. Perform the non-negative least squares fit
    res = lsq_linear(A_fit_masked, y_fit_masked, bounds=bounds, max_iter=max_iter, tol=tolerance, verbose=verbose)
    coeffs = res.x  # shape (n_references + 2,)
    
    # 3. Reconstruct the best-fit PSF
    best_fit_psf = A_fit @ coeffs  # shape (n_pixels,)
    best_fit_psf = best_fit_psf.reshape(science_image.shape)
    rdi_image = science_image - best_fit_psf
    
    # save results for debug
    rdi_lastfit_params["mrdi"]["coeffs"] = coeffs
    rdi_lastfit_params["mrdi"]["n_references"] = len(reference_images)

    return rdi_image



# ---------------- #
# !-- Best RDI --! #
# ---------------- #


def apply_brdi(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    mask: np.ndarray = None,
) -> np.ndarray:
    """
    Applies RDI with the best image among references.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI. If a numpy array is provided, assumed to be a single reference image.

    Returns
    -------
    rdi_image : np.ndarray
        The RDI-processed image. The used reference (scaled) can be obtained through `science_image - rdi_image`.
    """
    if isinstance(reference_images, np.ndarray):
        assert reference_images.shape == science_image.shape, "If reference_images is a numpy array (rdi with only one reference), it must have the same shape as the science image!"
        reference_images = [reference_images]
    assert isinstance(reference_images, list), "reference_images must be a list of images"
    assert len(reference_images) > 0, "At least one reference image must be provided!"
    
    assert all([img.shape == science_image.shape for img in reference_images]), "All images must have the same shape!"
    
    if mask is None:
        mask = np.ones_like(science_image, dtype=bool)
    assert mask.shape == science_image.shape, "Mask must have the same shape as the images!"
    if np.sum(mask) < 10:
        raise ValueError("Mask must contain at least 10 pixels!")
    

    # --------------------- #
    # !-- Keep Best RDI --! #
    # --------------------- #
    
    best_loss = np.inf
    best_rdi_image = None
    best_reference_index = None
    
    for i, reference in enumerate(reference_images):
        residuals = apply_rdi(science_image, reference, mask)
        loss = np.nansum(residuals[mask]**2)
        if loss < best_loss:
            best_loss = loss
            best_rdi_image = residuals
            best_reference_index = i
        
    # save results for debug    
    rdi_lastfit_params["brdi"]["best_loss"] = best_loss
    rdi_lastfit_params["brdi"]["best_reference_index"] = best_reference_index
    
    # saved the scaling factor as used in apply_rdi
    rdi_lastfit_params["brdi"]["scaling_factor"] = np.sum(science_image[mask] * reference_images[best_reference_index][mask]) / np.sum(reference_images[best_reference_index][mask]**2)
    return best_rdi_image
    

def apply_wrdi(
    science_image: np.ndarray,
    reference_images: list[np.ndarray],
    mask: np.ndarray = None,
    gamma: float = 1.0,
    fluxes: list[float] = None,
):
    """
    Applied weighted RDI to a science image given a list of reference images and their corresponding fluxes.

    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI. Must be backeground subtracted, aligned, but not flux normalized.
        Their fluxes will be measured and used to weight the references.
    mask : np.ndarray, optional
        A boolean mask to define the fitting region for the very last scaling of the weighted reference image. If None, the full image is used.
    gamma : float, optional
        The proportionality between the flux and the errors. For instance, a constant noise level would
        correspond to gamma=0, while a Poisson noise would correspond to gamma=0.5. Default is 1.0, which
        corresponds to speckle noise. 
    fluxes : list[float], optional
        List of fluxes for each reference image. If None, the fluxes will be measured from the images, by simply taking the 
        maximum value of each image (which is itself proportional to the flux).
    
    Returns
    -------
    rdi_image : np.ndarray
        The RDI-processed image. The best fit model can be obtained through `science_image - rdi_image`.

    Notes
    -----
    The formula used here corresponds to minimizing sum_i w_i^2 F_i^2gamma with the constraint sum_i w_i F_i = 1.
    """
    
    # 1. Measure the fluxes of each PSF
    if fluxes is None:
        fluxes = np.array([np.nanmax(img) for img in reference_images])
    else:
        assert len(fluxes) == len(reference_images), "Number of fluxes must match number of reference images!"
        fluxes = np.array(fluxes)
    
    # 2. Compute the weights for each reference image
    weights = fluxes**(1 - 2*gamma) / np.sum(fluxes**(2 - 2*gamma))
    # this way, the weighted reference has a flux of 1, which we then scale up
    # to the flux of the star during RDI.

    # 3. Compute the weighted reference image
    weighted_reference = np.sum([w * img for w, img in zip(weights, reference_images)], axis=0)

    # 4. Apply RDI with the weighted reference image
    rdi_image = apply_rdi(science_image, weighted_reference, mask)
    return rdi_image


    
   


# --------------- #
# !-- PCA RDI --! #
# --------------- #

@check_imports("kneed")
def apply_pca(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    pca_masks:list[np.ndarray] = None,
    sharpness:float = 0,
    n_components:int = None
):
    """
    Applies PCA-based RDI to a science image given a list of reference images.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI.
    pca_masks : list[np.ndarray]
        One PCA subtraction will be performed per mask in this list. The masks should not intersect and their union should cover the full image.
    sharpness : float, optional
        An opimal k is found by the algorithm. If sharpness is 0, the optimal k will be used. Else, K = optimal_k * (1-sharpness) + len(S) * sharpness where S is the singular values array.
    n_components : int, optional
        If provided, this number of components will be used for all masks, overriding the optimal k found by the algorithm.
    """
    
    # ----------------- #
    # !-- Arguments --! #
    # ----------------- #
    
    # 1. Check references
    assert isinstance(reference_images, list), "reference_images must be a list of images (os a list of numpy arrays)!"
    assert len(reference_images) > 0, "At least one reference image must be provided!"
    assert isinstance(reference_images[0], np.ndarray), "reference_images must be a list of images (os a list of numpy arrays)!"
    assert all([img.shape == science_image.shape for img in reference_images]), "All images must have the same shape!"
    
    # 2. Check masks
    if pca_masks is None:
        pca_masks = [np.ones_like(science_image, dtype=bool)]
    assert isinstance(pca_masks, list), "pca_masks must be a list of masks (os a list of numpy arrays)!"
    assert isinstance(pca_masks[0], np.ndarray), "pca_masks must be a list of masks (os a list of numpy arrays)!"
    assert all([mask.shape == science_image.shape for mask in pca_masks]), "All masks must have the same shape as the images!"
    # let's sume masks as integers and check that we get ones everywhere
    sum_of_masks = np.sum(np.array(pca_masks, dtype=int), axis=0)
    assert np.all(sum_of_masks == 1), "The masks must not intersect and their union must cover the full image!"
    assert all([np.sum(mask) >= 2 * len(reference_images) for mask in pca_masks]), "Each mask must contain at least 2 times more pixels than reference images!"
    

    # ----------- #
    # !-- PCA --! #
    # ----------- #
    
    pca_model = np.zeros_like(science_image).flatten() # we will reshape at the end
    rdi_lastfit_params["pca"]["n_components"] = []
    rdi_lastfit_params["pca"]["knee_points"] = []
        
    with Task("Performing PCA"):
        pb = ProgressBar(pca_masks) if len(pca_masks) > 1 else pca_masks
        for mask in pb:
            
            # 1. Prepare data matrix
            X = np.array([img[mask].flatten() for img in reference_images]).T  # shape (n_pixels, n_references)
            #X_mean = np.mean(X, axis=1, keepdims=True)
            X_centered = X# - X_mean  # Center the data
            
            # 2. Compute SVD
            U, S, VT = np.linalg.svd(X_centered, full_matrices=False)
            
            # 3. Find optimal number of components using the elbow method
            from kneed import KneeLocator
            knee = KneeLocator(range(len(S)), S, curve='convex', direction='decreasing')
            k = knee.knee
            rdi_lastfit_params["pca"]["knee_points"].append(k)
            if k is None:
                k = min(1, len(S) // 10) # Fallback to 10% of components if knee not found
            k = np.round(k * (1 - sharpness) + len(S) * sharpness).astype(int)
            if n_components is not None:
                k = n_components
                assert k <= len(S), f"n_components must be less than or equal to the number of reference images ({len(S)})! Got {k}."
            rdi_lastfit_params["pca"]["n_components"].append(k)
            
            # 4. Project science image onto PCA basis
            y = science_image[mask].flatten()
            y_centered = y #- X_mean.flatten()
            U_k = U[:, :k]
            coefficients = U_k.T @ y_centered  # shape (k,)
            y_pca_model = U_k @ coefficients #+ X_mean.flatten()  # shape (n_pixels,)
            pca_model[mask.flatten()] = y_pca_model
    
    
    # ------------- #
    # !-- Model --! #
    # ------------- #
    
    pca_model = pca_model.reshape(science_image.shape)
    return science_image - pca_model
            
            
            
            
            

# ========================= #
# !   Error Propagation   ! #
# ========================= #

def propagate_errors(error_maps2D: list[np.ndarray], coeffs: np.ndarray) -> np.ndarray:
    """
    Propagate errors / uncertainties through a multilinear combination (for instance,
    RDI with one reference corresponds more or less to a linear combination
    with +1 and -1 or -scale).
    
    Parameters
    ----------
    error_maps2D : list[np.ndarray]
        n_image 2D arrays of shape (height, width) containing the error maps for each image. Assumed to be standard
        deviations (1-sigma uncertainties) and not variances.
    coeffs : np.ndarray
        1D array of shape (n_images,) containing the coefficients of the linear combination.
    """
    assert len(error_maps2D) == len(coeffs), "Number of error maps must match number of coefficients!"
    assert all([err_map.shape == error_maps2D[0].shape for err_map in error_maps2D]), "All error maps must have the same shape!"
    
    out = np.zeros_like(error_maps2D[0])
    for err_map, coeff in zip(error_maps2D, coeffs):
        out += (coeff**2) * (err_map**2)
    out = np.sqrt(out)
    return out



def propagate_mrdi(
    science_error:np.ndarray,
    reference_errors:list[np.ndarray],
):
    """
    Propagate errors through a multilinear RDI process. Retrieves the last used
    coefficients from `get_rdi_lastfit_params('mrdi')`. You mustn't have run
    another mrdi fit in the meantime.
    """
    coefficients = get_rdi_lastfit_params('mrdi').get('coeffs', None)
    n_references = get_rdi_lastfit_params('mrdi').get('n_references', None)
    assert len(reference_errors) == n_references, "Number of reference error maps must match number of references used in the last mrdi fit!"
    assert coefficients is not None, "No coefficients found for the last mrdi fit! Maybe you didn't run mrdi yet?"
    
    true_coefficients = coefficients[:-2]  # remove offset coefficients
    rdi_error = propagate_errors([science_error] + reference_errors, np.concatenate(([1], -true_coefficients)))
    return rdi_error

def propagate_brdi(
    science_error:np.ndarray,
    reference_errors:list[np.ndarray],
):
    """
    Propagate errors through a best RDI process. Retrieves the last used
    best reference index from `get_rdi_lastfit_params('brdi')`. You mustn't have run
    another brdi fit in the meantime.
    """
    best_reference_index = get_rdi_lastfit_params('brdi').get('best_reference_index', None)
    assert best_reference_index is not None, "No best reference index found for the last brdi fit! Maybe you didn't run brdi yet?"
    
    rdi_error = propagate_errors(
        [science_error, reference_errors[best_reference_index]],
        [1, -get_rdi_lastfit_params('brdi').get('scaling_factor', 1)]
    )
    return rdi_error
    
  