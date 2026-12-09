# Slide an L x W rectangular summation kernel (top-hat, unweighted) over a boolean array, and
# plot the result. L is along y (rows), W along x (columns). The kernel is kept fully inside
# the array (no edge padding), so for an (ny, nx) array the map is (ny - L + 1, nx - W + 1).
#
# Usage as a module, e.g.:
#   import sys; sys.path.insert(0, '/path/to/nice/modules')
#   from box_sum import box_sum, plot_box_sum, plot_box_sum_hist
#   sums = box_sum(bad_in_region, L=8, W=16)
#   plot_box_sum(bad_in_region, L=8, W=16, file_name_write='box_sum.png')
#   plot_box_sum_hist(bad_in_region, L=8, W=16, file_name_write='box_sum_hist.png')

import numpy as np
import matplotlib.pyplot as plt

from best_region import bad_pixel_counts

# the histogram gets at most about this many bins; beyond that, bins are several counts wide
N_BINS_MAX_DEFAULT = 100


def box_sum(arr, L, W):
    '''
    Number of True elements in an L x W box, at every position of the box on the array

    INPUTS:
    arr (ndarray): 2D array; cast to bool (nonzero = True)
    L (int): kernel size along y (rows)
    W (int): kernel size along x (columns)

    OUTPUTS:
    sums (ndarray[int]): shape (ny - L + 1, nx - W + 1); sums[y0, x0] is the number of True
        elements in arr[y0:y0 + L, x0:x0 + W]
    '''
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f'Array must be 2D; got shape {arr.shape}')

    # same summed-area-table calculation as for the best-region search
    return bad_pixel_counts(arr.astype(bool), (L, W))


def plot_box_sum(arr, L, W, file_name_write=None, title_plot=None, as_percent=False):
    '''
    Plot, side by side: the boolean array, and the L x W box-sum map. The map is drawn in the
    array's pixel coordinates, with each value at the center of its box, so the two panels
    line up.

    INPUTS:
    arr (ndarray): 2D array; cast to bool (nonzero = True)
    L (int): kernel size along y (rows)
    W (int): kernel size along x (columns)
    file_name_write (str or None): file to save the plot to; None = show it instead
    title_plot (str or None): overall title of the plot
    as_percent (bool): plot the map as percent of the box that is True, instead of the number

    OUTPUTS:
    sums (ndarray[int]): the box-sum map, from box_sum()
    '''
    arr_bool = np.asarray(arr).astype(bool)
    ny, nx = arr_bool.shape
    sums = box_sum(arr_bool, L, W)
    n_box = L * W

    map_plot = 100. * sums / n_box if as_percent else sums
    label_map = (f'True elements in {L}x{W} box (%)' if as_percent
                 else f'True elements in {L}x{W} box (number)')

    # map element [y0, x0] belongs to the box centered at (x0 + (W-1)/2, y0 + (L-1)/2)
    dx, dy = (W - 1) / 2., (L - 1) / 2.
    extent = (dx - 0.5, dx + sums.shape[1] - 0.5, dy - 0.5, dy + sums.shape[0] - 0.5)

    fig, (ax_arr, ax_map) = plt.subplots(1, 2, figsize=(14, 6.5))

    ax_arr.imshow(arr_bool, origin='lower', interpolation='nearest', cmap='gray_r')
    ax_arr.set_title(f'Input: {ny}x{nx} (y, x), {arr_bool.sum()} True '
                     f'({100. * arr_bool.mean():.3f}%, black)', fontsize=10)

    im = ax_map.imshow(map_plot, origin='lower', interpolation='nearest', cmap='viridis',
                       extent=extent)
    ax_map.set_title(f'{L}x{W}-pix (y, x) box sum, stepped by 1 pix, no edge padding\n'
                     f'map is {sums.shape[0]}x{sums.shape[1]}, plotted at box centers; '
                     f'min {sums.min()}, median {np.median(sums):.0f}, max {sums.max()} '
                     f'of {n_box}', fontsize=10)
    fig.colorbar(im, ax=ax_map, label=label_map)

    for ax in (ax_arr, ax_map):
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(-0.5, ny - 0.5)
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')

    if title_plot is not None:
        fig.suptitle(title_plot)
    fig.tight_layout()

    if file_name_write is None:
        plt.show()
    else:
        plt.savefig(file_name_write, dpi=200)
        plt.close()

    return sums


def plot_box_sum_hist(arr, L, W, file_name_write=None, title_plot=None, log_y=False,
                      n_bins_max=N_BINS_MAX_DEFAULT):
    '''
    Histogram of the number of True (bad) pixels in the L x W box, over all positions of the
    box on the array. Bins are whole numbers of pixels (one bin per count, or several counts
    per bin if the range is wider than n_bins_max). A second x-axis on top gives the same
    numbers as percent of the box.

    INPUTS:
    arr (ndarray): 2D array; cast to bool (nonzero = True)
    L (int): kernel size along y (rows)
    W (int): kernel size along x (columns)
    file_name_write (str or None): file to save the plot to; None = show it instead
    title_plot (str or None): overall title of the plot
    log_y (bool): logarithmic y-axis
    n_bins_max (int): at most about this many bins

    OUTPUTS:
    sums (ndarray[int]): the box-sum map, from box_sum()
    '''
    sums = box_sum(arr, L, W)
    n_box = L * W
    n_pos = sums.size
    s_min, s_med, s_max = int(sums.min()), np.median(sums), int(sums.max())

    # integer bin edges at half-integers, so each bin is centered on whole counts
    bin_width = max(1, int(np.ceil((s_max - s_min + 1) / n_bins_max)))
    edges = np.arange(s_min - 0.5, s_max + bin_width + 0.5, bin_width)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(sums.ravel(), bins=edges, color='C0', edgecolor='k', linewidth=0.5)
    ax.axvline(s_med, color='k', linestyle='dashed', linewidth=1,
               label=f'median {s_med:.0f} ({100. * s_med / n_box:.3f}%)')
    ax.axvline(s_min, color='red', linestyle='dotted', linewidth=1,
               label=f'min {s_min} ({100. * s_min / n_box:.3f}%)')
    ax.legend(fontsize=9)
    if log_y:
        ax.set_yscale('log')
    ax.set_xlabel(f'bad pix in {L}x{W}-pix (y, x) box (number)')
    ax.set_ylabel('box positions (number)')
    ax_pct = ax.secondary_xaxis('top', functions=(lambda n: 100. * n / n_box,
                                                  lambda p: p * n_box / 100.))
    ax_pct.set_xlabel('bad pix in box (%)')
    ax.set_title(f'{n_pos} box positions ({sums.shape[0]}x{sums.shape[1]}, stepped by 1 pix, '
                 f'no edge padding); bin width {bin_width} pix\n'
                 f'min {s_min}, median {s_med:.0f}, max {s_max} of {n_box} pix bad',
                 fontsize=10)

    if title_plot is not None:
        fig.suptitle(title_plot)
    fig.tight_layout()

    if file_name_write is None:
        plt.show()
    else:
        plt.savefig(file_name_write, dpi=200)
        plt.close()

    return sums
