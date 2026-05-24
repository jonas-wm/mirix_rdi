
from oakley import Message
import numpy as np
from .bkgsub_utils import remove_background
from .fft_utils import align_image, remove_bad_pixel, fill_nans_image, apply_rdi

from .plot_utils import get_xy_arcsec, get_r_arcsec
from scipy.optimize import lsq_linear

import numpy as np
from oakley import *
from kneed import KneeLocator
from .fft_utils import remove_bad_pixel, fill_nans_image, align_image, find_star_position
from .plot_utils import get_r_arcsec, get_theta_arcsec, get_xy_arcsec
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
    "pca": {}
}

def get_rdi_lastfit_params(rdi_type:Literal['brdi', 'mrdi', 'pca']) -> dict:
    """
    Last call of RDI fitting saved parameters here. Use this function to retrieve them.
    
    Parameters
    ----------
    rdi_type : Literal['brdi', 'mrdi', 'pca']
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



def get_radial_mask(science_image:np.ndarray, radius_arcsec:float, pixel_scale_arcsec:float = 0.11, coords:list = None) -> np.ndarray:
    """
    Generate a circular mask for a given radius.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image, with the star (used for centering). Do not input the residuals!! If you want the 
        center of the image, input all zeros.
    radius_arcsec : float
        Radius in arcseconds for the circular mask.
    pixel_scale_arcsec : float, optional
        Pixel scale in arcseconds/pixel, by default 0.11. If set to 1, radius_arcsec is interpreted as pixels.
    coords : list, optional
        Coordinates to center the mask on (this disables automatic star finding). Must be a tuple or list of (x_arcsec, y_arcsec), by default None.
        `[0,0]` is the image center.
        
    Returns
    -------
    np.ndarray
        Boolean mask with True inside the radius and False outside. To use for `apply_mrdi` and `apply_brdi`.
    """
    if coords is not None:
        assert len(coords) == 2, "coords must be a tuple or list of (x_arcsec, y_arcsec)"
        star_x, star_y = coords
    else:
        try:
            star_x, star_y = find_star_position(science_image, centered=True, pixel_scale_arcsec=pixel_scale_arcsec)
        except:
            Message("Could not find star position. Assuming star is at image center.", "?")
            star_x, star_y = 0, 0

    RR = get_r_arcsec(science_image, pixel_scale_arcsec=pixel_scale_arcsec, star_pos_arcsec=(star_x, star_y))
    mask = RR <= radius_arcsec
    return mask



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
    remove_bad_pixels:bool = False,
    remove_nans:bool = False,
    remove_backgrounds:bool = False,
    align_references:bool = False,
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
    remove_bad_pixels : bool, optional
        Whether to remove bad pixels from the images before fitting, by default False.
    remove_nans : bool, optional
        Whether to fill NaNs in the images before fitting, by default False. Automatically set to True if remove_bad_pixels is True.
    remove_backgrounds : bool, optional
        Whether to remove backgrounds from the images before fitting, by default True.
    align_references : bool, optional
        Whether to align the reference images to the science image before fitting, by default True.

    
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
    
    # --------------------- #
    # !-- Preprocessing --! #
    # --------------------- #
    
    if remove_bad_pixels:
        science_image = remove_bad_pixel(science_image)
        reference_images = [remove_bad_pixel(img) for img in reference_images]
    
    if remove_nans or remove_bad_pixels:
        science_image = fill_nans_image(science_image)
        reference_images = [fill_nans_image(img) for img in reference_images]
    
    if remove_backgrounds:
        science_image = remove_background(science_image)
        reference_images = [remove_background(img) for img in reference_images]
    
    if align_references:
        reference_images = [align_image(img, science_image) for img in reference_images]
    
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
    remove_bad_pixels:bool = False,
    remove_nans:bool = False,
    remove_backgrounds:bool = False,
    align_references:bool = False
) -> np.ndarray:
    """
    Applies RDI with the best image among references.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process.
    reference_images : list[np.ndarray]
        List of reference images to use for RDI. If a numpy array is provided, assumed to be a single reference image.
    remove_bad_pixels : bool, optional
        Whether to remove bad pixels from the images before fitting, by default False.
    remove_nans : bool, optional
        Whether to fill NaNs in the images before fitting, by default False. Automatically set to True if remove_bad_pixels is True.
    remove_backgrounds : bool, optional
        Whether to remove backgrounds from the images before fitting, by default True.
    align_references : bool, optional
        Whether to align the reference images to the science image before fitting, by default True.
    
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
    # !-- Preprocessing --! #
    # --------------------- #
    
    if remove_bad_pixels:
        science_image = remove_bad_pixel(science_image)
        reference_images = [remove_bad_pixel(img) for img in reference_images]
    
    if remove_nans or remove_bad_pixels:
        science_image = fill_nans_image(science_image)
        reference_images = [fill_nans_image(img) for img in reference_images]
    
    if remove_backgrounds:
        science_image = remove_background(science_image)
        reference_images = [remove_background(img) for img in reference_images]
    
    if align_references:
        reference_images = [align_image(img, science_image) for img in reference_images]
    
    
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
    

    
   


# --------------- #
# !-- PCA RDI --! #
# --------------- #


def get_pca_masks(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    l_over_D_arcsec:float = 0.5,
    radial_bins_tries:list[float] = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987],
    pizza_slices:int = 6,
) -> list[np.ndarray]:
    """
    Generate PCA masks based on radial and angular divisions of the image.
    
    Parameters
    ----------
    science_image : np.ndarray
        The science image to process (necessary to know the shape).
    reference_images : list[np.ndarray]
        List of reference images to use for RDI (necessary to know the number of references).
    l_over_D_arcsec : float, optional
        The lambda/D value in arcseconds, by default 0.5 (approx value for MIRI)
    radial_bins_tries : list[float], optional
        List of multiples of lambda/D to try for radial bin edges, by default [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]
    pizza_slices : int, optional
        Number of angular divisions (pizza slices) to create, by default 6. If set to 1, no angular division is performed. Angular divisions are only performed for radial bins beyond the first one, assumed to be isotropic.
    """
    
    # 1. Check references
    assert isinstance(reference_images, list), "reference_images must be a list of images (os a list of numpy arrays)!"
    assert isinstance(reference_images[0], np.ndarray), "reference_images must be a list of images (os a list of numpy arrays)!"
    assert all([img.shape == science_image.shape for img in reference_images]), "All images must have the same shape!"
    
    # 2. Define masks (aim for 1.1 lambda/D unit width, have at least 2 times more pixels than references in each mask)
    n_references = len(reference_images)
    RR = get_r_arcsec(science_image)
    DD = get_theta_arcsec(science_image) # between -pi and +pi
    assert n_references < science_image.size / 2, "There are too many reference images compared to the number of pixels!"
    l_over_D_arcsec *= 1.1 # empirically better
    
    masks = []
    
    # 3. Create Pizza slices
    pizza_slice_masks = []
    if pizza_slices > 1:
        for pizza_slice in range(pizza_slices):
            theta_min = 2*np.pi / pizza_slices * pizza_slice - np.pi
            theta_max = 2*np.pi / pizza_slices * (pizza_slice + 1) - np.pi
            if pizza_slice == pizza_slices - 1:
                theta_max += 1e-3  # ensure we cover the full circle
            pizza_slice_masks.append(
                (DD >= theta_min) & (DD < theta_max)
            )
    else:
        pizza_slice_masks.append(np.ones_like(science_image, dtype=bool))
        
    # 4. Create radial bins
    # choose first radial area so that it contains at least 2 * n_references pixels
    # pick a multiple of l/D always
    radial_bins = [0]
    for i in radial_bins_tries: # idk why but makes sense to me
        r_max = i * l_over_D_arcsec
        mask = (RR >= radial_bins[-1]) & (RR < r_max)
        if len(radial_bins) == 1: # first bin is isotropic
            if np.sum(mask) >= 2 * n_references:
                radial_bins.append(r_max)
        else:
            if np.sum(mask) >= 2 * n_references * 6: # account for pizza slices
                radial_bins.append(r_max)
        if i*l_over_D_arcsec > np.max(RR):
            break
    # remove all bins higher than max x or max y
    X,Y = get_xy_arcsec(science_image)  
    max_r = min(np.max(np.abs(X)), np.max(np.abs(Y)))
    radial_bins = [rb for rb in radial_bins if rb < max_r*0.9] # let's keep some margin for the last bin  
    
        
    radial_bins[-1] = np.max(RR) + 1e-3 # ensure we cover the full image
    radial_masks = [(RR >= radial_bins[i]) & (RR < radial_bins[i+1]) for i in range(len(radial_bins)-1)]
    
    # 5. Combine pizza slices and radial bins
    for i, radial_mask in enumerate(radial_masks):
        if i == 0:
            masks.append(radial_mask)  # first mask is isotropic
        else:
            for pizza_slice_mask in pizza_slice_masks:
                masks.append(radial_mask & pizza_slice_mask)
    
    return masks
    
    
    
    
    
    
    
    


def apply_pca(
    science_image:np.ndarray,
    reference_images:list[np.ndarray],
    pca_masks:list[np.ndarray] = None,
    sharpness:float = 0,
    remove_bad_pixels:bool = False,
    remove_nans:bool = False,
    remove_backgrounds:bool = False,
    align_references:bool = False,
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
    remove_bad_pixels : bool, optional
        Whether to remove bad pixels from the images before fitting, by default False.
    remove_nans : bool, optional
        Whether to fill NaNs in the images before fitting, by default False. Automatically set to True if remove_bad_pixels is True.
    remove_backgrounds : bool, optional
        Whether to remove backgrounds from the images before fitting, by default False.
    align_references : bool, optional
        Whether to align reference images to the science image before fitting, by default False.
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
    
    # --------------------- #
    # !-- Preprocessing --! #
    # --------------------- #
    
    if remove_bad_pixels:
        science_image = remove_bad_pixel(science_image)
        reference_images = [remove_bad_pixel(img) for img in reference_images]
    
    if remove_nans or remove_bad_pixels:
        science_image = fill_nans_image(science_image)
        reference_images = [fill_nans_image(img) for img in reference_images]
    
    if remove_backgrounds:
        science_image = remove_background(science_image)
        reference_images = [remove_background(img) for img in reference_images]
    
    if align_references:
        reference_images = [align_image(img, science_image) for img in reference_images]
    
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
            X_mean = np.mean(X, axis=1, keepdims=True)
            X_centered = X - X_mean  # Center the data
            
            # 2. Compute SVD
            U, S, VT = np.linalg.svd(X_centered, full_matrices=False)
            
            # 3. Find optimal number of components using the elbow method
            knee = KneeLocator(range(len(S)), S, curve='convex', direction='decreasing')
            k = knee.knee
            rdi_lastfit_params["pca"]["knee_points"].append(k)
            if k is None:
                k = min(1, len(S) // 10) # Fallback to 10% of components if knee not found
            k = np.round(k * (1 - sharpness) + len(S) * sharpness).astype(int)
            rdi_lastfit_params["pca"]["n_components"].append(k)
            
            # 4. Project science image onto PCA basis
            y = science_image[mask].flatten()
            y_centered = y - X_mean.flatten()
            U_k = U[:, :k]
            coefficients = U_k.T @ y_centered  # shape (k,)
            y_pca_model = U_k @ coefficients + X_mean.flatten()  # shape (n_pixels,)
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
    
  