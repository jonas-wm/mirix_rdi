
import matplotlib.pyplot as plt


def get_mpl_mode(
    figsize,
    dpi: int = 300,
    doc_fontsize_pt: int = 10,
    doc_linewidth_cm: float = 8.6, # 17.8 for will width plots
    shrink_factor: float = 0.9
) -> dict:
    """
    A class to use with matplotlib `rc_context` intended
    to make text and labels with the appropriate size
    for a Latex document.

    Parameters
    ----------
    figsize : tuple, optional
        The relative size of the figure in inches. Only the ratio
        between the width and height matters, since everything inside
        the figure will be scaled accordingly.
    dpi : int, optional
        The dots per inch of the figure.
    doc_fontsize_pt : int, optional
        The fontsize in points of the text in the document.
    doc_linewidth_cm : float, optional
        The linewidth in centimeters of the lines in the document. Around 8-9 cm 
        for a single column, 17-18 cm for a double column.
    shrink_factor : float, optional
        Comapred to the document's font size, how much smaller the font size
        in the figure should be. For example, if the document's font size is 10 pt,
        and the shrink factor is 0.9, the font size of axis labels will be 9 pt,
        the font size of tick labels and legend labels will be 8 pt.

    Returns
    -------
    dict
        A dictionary with the matplotlib rcParams to use
        with `rc_context`:
        ```
        with plt.rc_context(get_mpl_mode()):
            plt.figure()
            # your plotting code here
        ```
    """
    # 1. Convert figure width from inches to cm
    figure_width_cm = figsize[0] * 2.54

    # 2. Compute the scale factor between doc and fig
    scale_factor = figure_width_cm / doc_linewidth_cm

    # 3. Compute font sizes in points for the figure
    axes_titlesize_pt = doc_fontsize_pt * shrink_factor * scale_factor
    axes_labelsize_pt = doc_fontsize_pt * shrink_factor * scale_factor
    xtick_labelsize_pt = doc_fontsize_pt * shrink_factor**2 * scale_factor
    ytick_labelsize_pt = doc_fontsize_pt * shrink_factor**2 * scale_factor
    legend_fontsize_pt = doc_fontsize_pt * shrink_factor**2 * scale_factor
    legend_title_fontsize_pt = doc_fontsize_pt * shrink_factor * scale_factor
    figure_titlesize_pt = doc_fontsize_pt * scale_factor

    # 4. Create the rcParams dictionary
    return {
        "figure.figsize": figsize,
        "figure.dpi": dpi,
        "font.size": xtick_labelsize_pt,
        "axes.titlesize": axes_titlesize_pt,
        "axes.labelsize": axes_labelsize_pt,
        "xtick.labelsize": xtick_labelsize_pt,
        "ytick.labelsize": ytick_labelsize_pt,
        "legend.fontsize": legend_fontsize_pt,
        "legend.title_fontsize": legend_title_fontsize_pt,
        "figure.titlesize": figure_titlesize_pt
    }
