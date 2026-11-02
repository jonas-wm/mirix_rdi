
import numpy as np
from .snr_utils_old import get_snr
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
    snr_map: np.ndarray,
    star_mask: np.ndarray = None,
    det_nsigma: float = 10.0,
    loc_nsigma: float = 5.0,
    positive_only:bool = False
) -> list[np.ndarray]:
    """
    Finds sources (regions with SNR above a specified treshold)
    in a 2D image array, optionally excluding a masked region 
    (the region close to the star where speckles are present).

    Parameters
    ----------
    snr_map : np.ndarray
        Array containing the signal-to-noise ratio values.
        Use `get_snr` to compute the SNR map from an image and a filter.
    star_mask : np.ndarray, optional
        Radial mask, to exclude the region close to the star.
    det_nsigma : float, optional
        SNR treshold to detect as a source, by default 10.0.
    loc_nsigma : float, optional
        For each source, the algorithm takes all neighbour 
        pixels with SNR above this treshold to define the source 
        region.
    positive_only : bool, optional
        If True, only consider positive SNR values as sources, by
        default False.
    
    Returns
    -------
    list[np.ndarray]
        List of boolean masks, each corresponding to a detected source.
    """

    # 1. Compute SNR
    #snr_map = get_snr(
    #    image_array2d=image_array2d,
    #    psf_or_filter=filter
    #)

    # 2. Regions with SNR above the treshold
    source_mask = np.abs(snr_map) > det_nsigma if not positive_only else snr_map > det_nsigma
    
    # 3. Identify individual sources
    labeled_sources, n_sources = label(source_mask)
    source_masks = [
        (labeled_sources == i) for i in range(1, n_sources + 1)
    ]
    # remove any source that touches the star mask
    if star_mask is not None:
        source_masks = [
            mask for mask in source_masks
            if not np.any(mask & star_mask)
        ]
    # add neighboring pixels above the localisation treshold
    source_mask_lower_treshold = np.abs(snr_map) > loc_nsigma if not positive_only else snr_map > loc_nsigma
    labeled_source_mask_lt, n_sources_lt = label(source_mask_lower_treshold)
    source_masks_lt = []
    for i in range(1, n_sources_lt + 1):
        source_mask_i = (labeled_source_mask_lt == i)
        # check if this source overlaps with any of the previously found sources
        if any(np.any(source_mask_i & mask) for mask in source_masks):
            source_masks_lt.append(source_mask_i)
    source_masks = source_masks_lt
    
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

    # sort by distance to the center of the image
    center = (np.array(snr_map.shape) - 1) / 2
    source_masks = sorted(
        source_masks,
        key=lambda mask: np.linalg.norm(np.array(np.where(mask)).mean(axis=1) - center)
    )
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
        if k!=2:
            assert rotated.shape == image_array2d.shape, "Image must be square to be rotated by 90 or 270 degrees."
        image_array2d[nan_mask] = rotated[nan_mask]
    return image_array2d
