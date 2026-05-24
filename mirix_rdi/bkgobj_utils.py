
import numpy as np
from .snr_utils import get_snr
from scipy.ndimage import label

# -------------------------- #
# !-- Mask manipulations --! #
# -------------------------- #

def get_perimeter(mask: np.ndarray) -> np.ndarray:
    """
    Compute the perimeter of a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        2D binary array where True values represent the object.

    Returns
    -------
    np.ndarray
        The perimeter of the object in the mask.
    """
    left_border = np.roll(mask, 1, axis=1) - mask.astype(int)
    right_border = np.roll(mask, -1, axis=1) - mask.astype(int)
    top_border = np.roll(mask, 1, axis=0) - mask.astype(int)
    bottom_border = np.roll(mask, -1, axis=0) - mask.astype(int)
    perimeter = (left_border > 0) | (right_border > 0) | (top_border > 0) | (bottom_border > 0)
    return perimeter

def extend_mask(mask: np.ndarray, n_pixels: int = 1) -> np.ndarray:
    """
    Extend a binary mask by a specified number of pixels in all directions.

    Parameters
    ----------
    mask : np.ndarray
        2D binary array where True values represent the object.
    n_pixels : int
        Number of pixels to extend the mask.

    Returns
    -------
    np.ndarray
        Extended binary mask.
    """
    extended_mask = mask.copy()
    for i in range(n_pixels):
        if i % 2 == 0: # need to alternate to keep a circular shape
            padded = np.pad(extended_mask, pad_width=1, mode='constant', constant_values=False)

            # combine the 3x3 neighborhood
            extended_mask = (
                padded[1:-1, 1:-1] |
                padded[:-2, 1:-1] |
                padded[2:, 1:-1] |
                padded[1:-1, :-2] |
                padded[1:-1, 2:] |
                padded[:-2, :-2] |
                padded[:-2, 2:] |
                padded[2:, :-2] |
                padded[2:, 2:]
            )
        else:
            perimeter = get_perimeter(extended_mask)
            extended_mask = extended_mask | perimeter
    return extended_mask


# --------------- #
# !-- Sources --! #
# --------------- #

def find_sources(
    image_array2d: np.ndarray,
    filter:str,
    star_mask: np.ndarray = None,
    nsigma: float = 10.0,
    circularity_threshold: float = None
) -> list[np.ndarray]:
    """
    Finds sources (regions with SNR above a specified treshold)
    in a 2D image array, optionally excluding a masked region 
    (the region close to the star where speckles are present).

    Parameters
    ----------
    image_array2d : np.ndarray
        Residuals
    filter : str
        Filter name. Used in SNR computation to generate a synthetic PSF.
    star_mask : np.ndarray, optional
        Radial mask, to exclude the region close to the star.
    nsigma : float, optional
        SNR treshold to
        consider as a source, by default 10.0.
    circularity_threshold : float, optional
        Minimum circularity to consider a source as valid, by default None (no threshold).
    
    Returns
    -------
    list[np.ndarray]
        List of boolean masks, each corresponding to a detected source.
    """

    # 1. Compute SNR
    snr_map = get_snr(
        image_array2d=image_array2d,
        filter=filter
    )

    # 2. Regions with SNR above the treshold
    source_mask = snr_map > nsigma
    
    # 3. Identify individual sources
    labeled_sources, n_sources = label(source_mask)
    source_masks = [
        (labeled_sources == i) for i in range(1, n_sources + 1)
        if np.sum(labeled_sources == i) >= 5
    ]
    # remove any source that touches the star mask
    if star_mask is not None:
        source_masks = [
            mask for mask in source_masks
            if not np.any(mask & star_mask)
        ]
    
    # remove any source that touches the edge of the image
    source_masks = [
        mask for mask in source_masks
        if not (
            mask[0, :].any() or
            mask[-1, :].any() or
            mask[:, 0].any() or
            mask[:, -1].any()
        )
    ]

    # remove sources that are not circular enough
    if circularity_threshold is not None:
        source_masks = [
            mask for mask in source_masks
            if (4 * np.pi * np.sum(mask)) / (get_perimeter(mask).astype(int).sum() ** 2 + 1e-3) > circularity_threshold
        ]

    return source_masks



def fill_areas_with_rotations(
    image_array2d: np.ndarray
) -> np.ndarray:
    """
    Fill nans by taking data from rotated versions of the image,
    to preserve the noise level.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D array with nans to be filled. Use `find_sources` to
        get masks, use them to replace sources with nans, and 
        use this function to fill the nans.
    """
    for k in [2, 1, 3]:
        nan_mask = np.isnan(image_array2d)
        if not np.any(nan_mask):
            break
        rotated = np.rot90(image_array2d, k=k)
        image_array2d[nan_mask] = rotated[nan_mask]
    return image_array2d


def remove_bkg_objects(
    image_array2d: np.ndarray,
    filter:str
) -> np.ndarray:
    """
    Locates background objects, removes them, and replaces them with
    pixels taken from rotated versions of the image, to preserve the 
    noise level.

    Parameters
    ----------
    image_array2d : np.ndarray
        Residuals to be cleaned.
    filter : str
        Filter name. Used in SNR computation to generate a synthetic PSF.
    
    Returns
    -------
    np.ndarray
        Cleaned residuals.
    """
    source_masks = find_sources(
        image_array2d=image_array2d,
        filter=filter
    )
    source_masks = [
        extend_mask(mask, n_pixels=3) for mask in source_masks
    ]
    for mask in source_masks:
        image_array2d[mask] = np.nan
    return fill_areas_with_rotations(image_array2d)