
from kneed import KneeLocator
import numpy as np

from .fft_utils import apply_rdi, shift_image
from .rgrid import RGrid
from oakley import *


# ------------- #
# !-- Utils --! #
# ------------- #

def _normalize_references(reference_images: list[np.ndarray], central_mask: np.ndarray) -> list[np.ndarray]:
    """
    Normalizes the reference images to the same flux by dividing by the total flux in the central mask.
    """
    # 1. Compute the total flux in the central mask for each reference image
    fluxes = np.array([np.sum(r[central_mask]) for r in reference_images])

    # 2. Normalize the reference images by dividing by the total flux
    normalized_references = [r / f for r, f in zip(reference_images, fluxes)]

    return normalized_references

def _compute_n_components(knee_points: list[int], sharpness: list[float], n_ref: int) -> list[int]:
    """
    Computes the number of components to use for each mask based on the knee point and sharpness.
    """
    n_components = np.array(knee_points) * (1 - np.array(sharpness)) + n_ref * np.array(sharpness)
    n_components = np.clip(np.round(n_components), 1, n_ref).astype(int).tolist()
    return n_components


# ----------- #
# !-- SVD --! #
# ----------- #

def _compute_pca_components(reference_images: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Computes the PCA components and the knee point for a given set of reference images.

    Returns
    -------
    components : np.ndarray
        The PCA components of shape (n_ref, n_pixels).
    knee_point : int
        The knee point in the singular values, indicating the optimal number of components to use.
    """
    # 1. Prepare the data matrix for PCA
    X = np.array(reference_images).T # shape (n_pixels, n_ref)

    # 2. Compute the SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    # U of shape (n_pixels, n_ref) --> the PCA components
    # S of shape (n_ref,) --> the eigenvalues of the covariance matrix
    # Vt of shape (n_ref, n_ref) --> the coefficients of the PCA components to rebuild the n_ref reference images from the n_ref PCA componenets
    U = U.T # shape (n_ref, n_pixels) --> the list of the PCA components

    # 3. Compute the knee point
    knee_locator = KneeLocator(range(len(S)), S, curve='convex', direction='decreasing')
    knee_point = knee_locator.knee
    if knee_point is None:
        knee_point = max(1, len(S) // 10) # fallback if knee point is not found
    return U, knee_point


# ------------------ #
# !-- Projection --! #
# ------------------ #

def _project_onto_pca_components(science_image: np.ndarray, components: np.ndarray, n_components: int) -> np.ndarray:
    """
    Projects the science image onto the PCA components and returns the residuals.

    Parameters
    ----------
    science_image : np.ndarray
        The science image to be projected. Shape (n_pixels,).
    components : np.ndarray
        The PCA components. Shape (n_ref, n_pixels).
    n_components : int
        The number of PCA components to use for the projection.

    Returns
    -------
    residuals : np.ndarray
        The residuals after projecting the science image onto the PCA components. Shape (n_pixels,).
    """
    # 1. Select the first n_components PCA components
    selected_components = components[:n_components] # shape (n_components, n_pixels)

    # 2. Project the science image onto the selected PCA components
    coefficients = selected_components @ science_image # shape (n_components,)
    
    # 3. Reconstruct the science image from the PCA components and coefficients
    reconstruction = selected_components.T @ coefficients # shape (n_pixels,)

    # 4. Compute the residuals
    residuals = science_image - reconstruction

    return residuals




# ----------- #
# !-- RDI --! #
# ----------- #

def apply_pca(
    science_image: np.ndarray,
    reference_images: list[np.ndarray],
    pca_masks: list[np.ndarray] = None,
    sharpness: float | list[float] = 0.0,
    n_components_override: int | list[int] = None,
    normalize: bool = False,
    subtract_mean: bool = True,
    _components_per_mask: list[np.ndarray] = None,
    _knee_point_per_mask: list[int] = None,
    metadata: dict = {}
):
    """
    Applies PCA-based RDI to a science image given a list of refernece images.

    Parameters
    ----------
    science_image : np.ndarray
        The science image to be processed.
    reference_images : list[np.ndarray]
        A list of reference images to be used for PCA. Array of shape (n_ref, **science_image.shape).
    pca_masks : list[np.ndarray], optional
        One PCA subtraction will be performed per mask in this list. The masks should not intersect and their union should cover the full image.
    sharpness : float | list[float] | np.ndarray, optional
        How to decide the number of components to use for each mask based on the knee point. If sharpness is 0, the optimal k will be used. Else, K = optimal_k * (1-sharpness) + len(S) * sharpness where S is the singular values array.
    n_components_override : int | list[int] | np.ndarray, optional
        If provided, this number of components will be used for all masks, overriding the optimal k found by the algorithm.
    normalize : bool, optional
        If True, the reference images will be normalized to the same flux. This is useful if your references contain several stars of different brightness. Otherwise, do not, this would remove a potentially important degree of freedom in the PCA.
    subtract_mean : bool, optional
        If True, the mean of the reference images will be subtracted before performing PCA.
        This helps avoiding the first PCA components from being dominated by the mean of the references.
    _components_per_mask : list[np.ndarray], optional
        Pre-computed PCA components to use for the projection. If provided, the PCA will not be recomputed and the knee points will not be computed. This is used internally for throughput computation.
    _knee_point_per_mask : list[int] | np.ndarray, optional
        Pre-computed knee points to use for the projection. If provided, the PCA will not be recomputed and the knee points will not be computed. This is used internally for throughput computation.
    metadata : dict, optional
        Metadata that will be modified in place to include necessary information for debug, reproduction and throughput analysis.
    
    Notes
    -----
    References will be normalized to the same flux by divding by the total
    flux in the first mask.
    """
    not_array_objects = [
        sharpness, n_components_override, _knee_point_per_mask
    ]
    for obj in not_array_objects:
        assert not isinstance(obj, np.ndarray), f"sharpness, n_components_override, and _knee_point_per_mask should not be a numpy array! Use a list instead."

    # 1. Check arguments
    # a. Science and references
    assert isinstance(science_image, np.ndarray), "Science image must be a numpy array!"
    assert isinstance(reference_images, list), "Reference images must be a list of numpy arrays!"
    assert isinstance(reference_images[0], np.ndarray), "Reference images must be a list of numpy arrays!"
    assert science_image.shape == reference_images[0].shape, f"Science and reference images must have the same shape! Got {science_image.shape} and {reference_images[0].shape}."

    # b. PCA masks
    if pca_masks is None:
        pca_masks = [np.ones_like(science_image, dtype=bool)]
    assert isinstance(pca_masks, list), "PCA masks must be a list of numpy arrays!"
    assert isinstance(pca_masks[0], np.ndarray), "PCA masks must be a list of numpy arrays!"
    assert all([m.shape == science_image.shape for m in pca_masks]), "All PCA masks must have the same shape as the science image!"
    sum_of_masks = np.sum([m.astype(int) for m in pca_masks], axis=0)
    assert np.all(sum_of_masks == 1), "PCA masks must not intersect and their union must cover the full image!"
    assert all([np.sum(mask.astype(int)) >= 2 * len(reference_images) for mask in pca_masks]), f"Each mask must contain at least 2 times more pixels than reference images! Got {[np.sum(mask) for mask in pca_masks]} pixels and {len(reference_images)} reference images."

    # c. Truncation
    if not isinstance(sharpness, list):
        sharpness = [sharpness] * len(pca_masks)
    assert len(sharpness) == len(pca_masks), f"Length of sharpness must match length of pca_masks! Got {len(sharpness)} and {len(pca_masks)}."

    if n_components_override is not None:
        if not isinstance(n_components_override, list):
            n_components_override = [n_components_override] * len(pca_masks)
        assert len(n_components_override) == len(pca_masks), f"Length of n_components_override must match length of pca_masks! Got {len(n_components_override)} and {len(pca_masks)}."
    

    
    # 2. Normalize reference images if requested
    if normalize:
        reference_images = _normalize_references(reference_images, pca_masks[0])

    # 3. Subtract the mean of the reference images if requested
    if subtract_mean:
        mean_reference = np.mean(reference_images, axis=0)
        reference_images = [r - mean_reference for r in reference_images] # shape (n_ref, ny, nx)
        science_image = apply_rdi(science_image, mean_reference) # automatic scaling # shape (ny, nx)

    # 4. Apply the masks
    science_image_per_mask = [science_image[mask].flatten() for mask in pca_masks] # list of arrays of shape (n_pixels_in_mask,)
    reference_images_per_mask = [np.array([r[mask].flatten() for r in reference_images]) for mask in pca_masks] # list of arrays of shape (n_ref, n_pixels_in_mask)

    # 5. Get PCA components and knee points for each mask
    if _components_per_mask is not None and _knee_point_per_mask is not None:
        components_per_mask = _components_per_mask
        knee_point_per_mask = _knee_point_per_mask
    else:
        components_per_mask = []
        knee_point_per_mask = []
        for i in range(len(pca_masks)):
            components_i, knee_point_i = _compute_pca_components(reference_images_per_mask[i])
            components_per_mask.append(components_i)
            knee_point_per_mask.append(knee_point_i)

    # 6. Decide the number of components to use for each mask based on the knee point and sharpness
    if n_components_override is not None:
        n_components_per_mask = n_components_override
    else:
        n_components_per_mask = _compute_n_components(np.array(knee_point_per_mask), np.array(sharpness), n_ref=len(reference_images))

    # 7. Project science image onto PCA components and get residuals
    residuals = np.zeros_like(science_image)
    for i in range(len(pca_masks)):
        residuals[pca_masks[i]] = _project_onto_pca_components(
            science_image_per_mask[i],
            components_per_mask[i],
            n_components_per_mask[i]
        )

    metadata["pca_masks"] = pca_masks
    metadata["components_per_mask"] = components_per_mask
    metadata["knee_point_per_mask"] = knee_point_per_mask
    metadata["n_components_per_mask"] = n_components_per_mask
    metadata["mean_reference"] = mean_reference if subtract_mean else None

    return residuals



# ------------------ #
# !-- Throughput --! #
# ------------------ #

def _pca_transmission_worker(dx, dy, companion_psf, kernel, pca_metadata):
    pca_masks = pca_metadata["pca_masks"] # shape (n_mask, ny, nx)
    components_per_mask = pca_metadata["components_per_mask"] # shape (n_mask, n_ref, n_pixels_in_mask)
    n_components_per_mask = pca_metadata["n_components_per_mask"] # shape (n_mask,)
    mean_reference = pca_metadata["mean_reference"] # shape (ny, nx) or None

    # a. Shift the companion PSF
    shifted_psf = shift_image(companion_psf, dx=dx, dy=dy, no_subpix=True) # just a np.roll here
    shifted_kernel = shift_image(kernel, dx=dx, dy=dy, no_subpix=True) # just a np.roll here
    if mean_reference is not None:
        shifted_psf = apply_rdi(shifted_psf, mean_reference)

    # b. Apply PCA to the shifted PSF
    residuals = np.zeros_like(companion_psf)
    for m_idx, mask in enumerate(pca_masks):
        residuals[mask] = _project_onto_pca_components(
            shifted_psf[mask].flatten(),
            components_per_mask[m_idx],
            n_components_per_mask[m_idx]
        )

    # c. measure flux
    flux_injected = np.sum(shifted_psf * shifted_kernel)
    flux_residual = np.sum(residuals * shifted_kernel)
    transmission = flux_residual / flux_injected
    return transmission


def get_pca_transmission_map(
    companion_psf: np.ndarray,
    pca_metadata: dict,
    kernel: np.ndarray = None,
    compute_mean_reference_throughput: bool = True,
    n_cpus:int = -1,
) -> np.ndarray:
    """
    Computes the PCA transmission map by injecting the companion PSF into the PCA algorithm
    and measuring throughput.

    Parameters
    ----------
    companion_psf : np.ndarray
        The companion PSF to be injected. Shape (ny, nx). Defines the shape of the output. 
        Should be centered i nthe image.
    pca_metadata : dict
        A dictionnary that was fed into the `apply_pca` function.
    kernel : np.ndarray, optional
        The kernel used for flux or SNR measurements. If not provided, the companion PSF
        will be used as the kernel. 
    compute_mean_reference_throughput : bool, optional
        If True, the throughput computation will include the mean reference subtraction of the PCA algorithm.
        This can be left out, because for instance `get_transmission_map` also includes this factor.
    n_cpus : int, optional
        The number of CPUs to use for the computation. If -1, all available CPUs will be used.
        If -2, all available CPUs minus 1 will be used. If 0, only the main CPU will be used.

        
    Returns
    -------
    transmission_map : np.ndarray
        The PCA transmission map. Shape (ny, nx). Values are between 0 and 1.
    """
    # 1. Get the PCA metadata
    # pca_masks = pca_metadata["pca_masks"] # shape (n_mask, ny, nx)
    # components_per_mask = pca_metadata["components_per_mask"] # shape (n_mask, n_ref, n_pixels_in_mask)
    # n_components_per_mask = pca_metadata["n_components_per_mask"] # shape (n_mask,)
    # mean_reference = pca_metadata["mean_reference"] # shape (ny, nx) or None

    # 2. Offset PSF and kernel to on-pixel center
    kernel = companion_psf if kernel is None else kernel
    assert companion_psf.shape == kernel.shape, f"Companion PSF and kernel must have the same shape! Got {companion_psf.shape} and {kernel.shape}."

    dx=dy=0
    if companion_psf.shape[0] % 2 == 0:
        dy = -0.5
    if companion_psf.shape[1] % 2 == 0:
        dx = -0.5
    companion_psf = shift_image(companion_psf, dx=dx, dy=dy)
    kernel = shift_image(kernel, dx=dx, dy=dy)

    # 3. Define the shifts that will be applied to cover the whole image
    rgrid = RGrid.from_image(companion_psf, pixel2arcsec=1)
    dxx, dyy = rgrid.xx, rgrid.yy # centered coordinates, both shape (ny, nx)
    # to each pixel, assign the shift that will move the companion PSF to that pixel
    dxx = dxx - dx
    dyy = dyy - dy # integers now!

    # 4. Compute the transmission map
    transmission_map = np.zeros_like(companion_psf)
    ij_list = [
        (i,j)
        for i in range(companion_psf.shape[0])
        for j in range(companion_psf.shape[1])
    ]
    with Task("Computing PCA transmission map..."):

        import multiprocessing as mp
        if n_cpus == 0:
            n_cpus = 1
        elif n_cpus < 0:
            n_cpus = mp.cpu_count() + n_cpus + 1
        n_cpus = min(max(1, n_cpus), mp.cpu_count())


        with mp.Pool(processes=n_cpus) as pool:
            results = pool.starmap(_pca_transmission_worker, ((dxx[i,j], dyy[i,j], companion_psf, kernel, pca_metadata) for i,j in ij_list))
        for idx, (i,j) in enumerate(ij_list):
            transmission_map[i,j] = results[idx]

        # clip to 1
        transmission_map = np.clip(transmission_map, 0, 1)

    return transmission_map

    
    
    
