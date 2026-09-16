
from oakley import Message
import numpy as np
from .bkgsub_utils import remove_background
from .fft_utils import align_image, remove_bad_pixels, fill_nans_image, apply_rdi, get_rdi_params
from .decorators import check_imports

from scipy.optimize import lsq_linear

import numpy as np
from oakley import *
from .fft_utils import remove_bad_pixels, fill_nans_image, align_image, find_star_position
from .bkgsub_utils import remove_background

from typing import Literal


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
    metadata: dict = {}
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

    Notes
    -----
    The returned metadata will contain the following keys:
    - "coeffs": the coefficients of the linear combination of reference images used to model the science image.
    - "intercept": the intercept used for the best fit model.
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
    
    metadata["coeffs"] = coeffs[:-2]  # exclude the last two coefficients (offsets)
    metadata["intercept"] = coeffs[-2] - coeffs[-1]

    return rdi_image



# ---------------- #
# !-- Best RDI --! #
# ---------------- #


def apply_brdi(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    mask: np.ndarray = None,
    flux_ratios:list = None,
    metadata: dict = {},
    loss_func: callable = lambda residuals, mask: np.nansum(residuals[mask]**2)
) -> np.ndarray:
    """
    Applies RDI with the best image among references.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI. If a numpy array is provided, assumed to be a single reference image.
    mask : np.ndarray, optional
        A boolean mask to define the fitting region. If None, the full image is used.
    flux_ratios : list, optional
        List of flux ratios for each reference image. Unless provided, the scaling factor is left to be determined
        by a fit, which will lead to severe oversubtraction in the presence of extended astrophysical signal (like
        a disk). If provided, the scaling factor is fixed to the provided value(s).
        Corresponds to science_flux / reference_flux.
    metadata : dict, optional
        Metadata that will be modified in place to include the best reference index, and the scaling factor
        used for the best reference image. This is useful for error propagation.
    loss_func : callable, optional
        A function that takes the residuals and the mask as input, and returns a scalar loss value.

    Returns
    -------
    rdi_image : np.ndarray
        The RDI-processed image. The used reference (scaled) can be obtained through `science_image - rdi_image`.
    
    Notes
    -----
    The returned metadata will contain the following keys:
    - "index": the index of the best reference image in the input list.
    - "scale": the scaling factor used for the best reference image.
    - "intercept": the intercept used for the best reference image.
    - "coeffs": a 1D array of length equal to the number of reference images, with scale at the index of the best reference image and 0 elsewhere.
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

    if flux_ratios is not None:
        assert len(flux_ratios) == len(reference_images), "Number of flux ratios must match number of reference images!"
        # if flux ratios are provided, we will scale the references accordingly
        reference_images = [img * ratio for img, ratio in zip(reference_images, flux_ratios)]
    

    # --------------------- #
    # !-- Keep Best RDI --! #
    # --------------------- #
    
    best_loss = np.inf
    best_rdi_image = None
    best_reference_index = None
    
    for i, reference in enumerate(reference_images):
        if flux_ratios is None:
            residuals = apply_rdi(science_image, reference, mask)
        else:
            residuals = science_image - reference * flux_ratios[i]

        loss = loss_func(residuals, mask)
        if loss < best_loss:
            best_loss = loss
            best_rdi_image = residuals
            best_reference_index = i
        
    # save results for debug
    metadata["index"] = best_reference_index
    if flux_ratios is not None:
        metadata["scale"] = flux_ratios[best_reference_index]
        metadata["intercept"] = 0
    else:
        metadata["scale"], metadata["intercept"] = get_rdi_params(
            science_image, reference_images[best_reference_index], mask
        )
    metadata["coeffs"] = np.array([1 if i == best_reference_index else 0 for i in range(len(reference_images))]) * metadata["scale"]

    return best_rdi_image
    

def apply_wrdi(
    science_image: np.ndarray,
    reference_images: list[np.ndarray],
    mask: np.ndarray = None,
    gamma: float = 1.0,
    fluxes: list[float] = None,
    metadata: dict = {}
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
    metadata : dict, optional
        Metadata that will be modified in place to include the weights used for each reference image. This is useful for error propagation.
    
    Returns
    -------
    rdi_image : np.ndarray
        The RDI-processed image. The best fit model can be obtained through `science_image - rdi_image`.

    Notes
    -----
    The formula used here corresponds to minimizing sum_i w_i^2 F_i^2gamma with the constraint sum_i w_i F_i = 1.

    The returned metadata will contain the following keys:
    - "coeffs": the weights used for each reference image.
    - "intercept": the intercept used for the best fit model.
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
    scale, intercept = get_rdi_params(science_image, weighted_reference, mask)
    metadata["coeffs"] = weights * scale
    metadata["intercept"] = intercept
    return rdi_image

   


# --------------- #
# !-- PCA RDI --! #
# --------------- #



# @check_imports("kneed")
# def apply_pca(
#     science_image:np.ndarray,
#     reference_images:list[np.ndarray],
#     pca_masks:list[np.ndarray] = None,
#     sharpness:float = 0,
#     # n_components:int = None,
#     normalize:bool = False,
#     subtract_mean:bool = True,
#     metadata: dict = {}
# ):
#     """
#     Applies PCA-based RDI to a science image given a list of reference images.
    
#     Parameters
#     ----------
#     science_image : np.ndarray
#         The science image to process.
#     reference_images : list[np.ndarray]
#         List of reference images to use for RDI.
#     pca_masks : list[np.ndarray]
#         One PCA subtraction will be performed per mask in this list. The masks should not intersect and their union should cover the full image.
#     sharpness : float, optional
#         An opimal k is found by the algorithm. If sharpness is 0, the optimal k will be used. Else, K = optimal_k * (1-sharpness) + len(S) * sharpness where S is the singular values array.
#     n_components : int, optional
#         If provided, this number of components will be used for all masks, overriding the optimal k found by the algorithm.
#     normalize : bool, optional
#         If True, the reference images will be normalized to the same flux. This is useful if your references contain several
#         stars of different brightness. Otherwise, do not, this would remove a potentially important degree of freedom in the PCA.
#     subtract_mean : bool, optional
#         If True, the mean of the reference images will be subtracted before performing PCA.
#         This helps avoiding the first PCA components from being dominated by the mean of the references.
#     metadata : dict, optional
#         Metadata that will be modified in place to include the knee points and number of components used for each mask. This is useful for error propagation.
    
#     Notes
#     -----
#     The metadata will contain the following keys:
#     - "knee_points": list of knee points found for each mask.
#     - "n_components": list of number of components used for each mask.

#     References will be normalized to the same flux by divding by the total
#     flux in the first mask.
#     """
    
#     # ----------------- #
#     # !-- Arguments --! #
#     # ----------------- #
    
#     # 1. Check references
#     assert isinstance(reference_images, list), "reference_images must be a list of images (os a list of numpy arrays)!"
#     assert len(reference_images) > 0, "At least one reference image must be provided!"
#     assert isinstance(reference_images[0], np.ndarray), "reference_images must be a list of images (os a list of numpy arrays)!"
#     assert all([img.shape == science_image.shape for img in reference_images]), "All images must have the same shape!"
    
#     # 2. Check masks
#     if pca_masks is None:
#         pca_masks = [np.ones_like(science_image, dtype=bool)]
#     assert isinstance(pca_masks, list), "pca_masks must be a list of masks (os a list of numpy arrays)!"
#     assert isinstance(pca_masks[0], np.ndarray), "pca_masks must be a list of masks (os a list of numpy arrays)!"
#     assert all([mask.shape == science_image.shape for mask in pca_masks]), "All masks must have the same shape as the images!"
#     # let's sume masks as integers and check that we get ones everywhere
#     sum_of_masks = np.sum(np.array(pca_masks, dtype=int), axis=0)
#     assert np.all(sum_of_masks == 1), "The masks must not intersect and their union must cover the full image!"
#     assert all([np.sum(mask) >= 2 * len(reference_images) for mask in pca_masks]), f"Each mask must contain at least 2 times more pixels than reference images! Got {[np.sum(mask) for mask in pca_masks]} pixels and {len(reference_images)} reference images."

#     # normalize inputs
#     if normalize:
#         reference_images = [img / np.nansum(img[pca_masks[0]]) for img in reference_images]

#     # ----------- #
#     # !-- PCA --! #
#     # ----------- #
    
#     pca_model = np.zeros_like(science_image).flatten() # we will reshape at the end
#     metadata["pca_masks"] = pca_masks
#     metadata["knee_points"] = []
#     metadata["n_components"] = []
#     metadata["components"] = [] # list of list of image, shape (n_mask, n_images, image_shape)
#     metadata["sharpness"] = sharpness

#     if subtract_mean:
#         mean_reference = np.median(reference_images, axis=0)
#         reference_images = [img - mean_reference for img in reference_images]
#         science_image = apply_rdi(science_image, mean_reference)
        
#     with Task("Performing PCA"):
#         pb = ProgressBar(pca_masks) if len(pca_masks) > 1 else pca_masks
#         for mask in pb:
            
#             # 1. Prepare data matrix
#             X = np.array([img[mask].flatten() for img in reference_images]).T  # shape (n_pixels, n_references)
#             X_centered = X # Center the data
            
#             # 2. Compute SVD
#             U, S, VT = np.linalg.svd(X_centered, full_matrices=False)
#             metadata["components"].append([U[:, i].T for i in range(U.shape[1])]) # shape (n_components, n_pixels_in_mask)
            
#             # 3. Find optimal number of components using the elbow method
#             from kneed import KneeLocator
#             knee = KneeLocator(range(len(S)), S, curve='convex', direction='decreasing')
#             k = knee.knee
#             metadata["knee_points"].append(k)
#             if k is None:
#                 k = min(1, len(S) // 10) # Fallback to 10% of components if knee not found
#             k = np.round(k * (1 - sharpness) + len(S) * sharpness).astype(int)
#             # clip k to be at least 1 and at most len(S)
#             k = max(1, min(k, len(S)))
#             metadata["n_components"].append(k)

#             # 4. Project science image onto PCA basis
#             y = science_image[mask].flatten()
#             y_centered = y
#             U_k = U[:, :k]
#             coefficients = U_k.T @ y_centered  # shape (k,)
#             y_pca_model = U_k @ coefficients  # shape (n_pixels,)
#             pca_model[mask.flatten()] = y_pca_model

#     # reshape components metadata to 2d images (with zeros outside the mask)
#     for i, mask in enumerate(pca_masks):
#         for j in range(len(metadata["components"][i])):
#             component_image = np.zeros_like(science_image)
#             component_image[mask] = metadata["components"][i][j]
#             metadata["components"][i][j] = component_image
    
    
#     # ------------- #
#     # !-- Model --! #
#     # ------------- #
    
#     pca_model = pca_model.reshape(science_image.shape)
#     return science_image - pca_model
            
