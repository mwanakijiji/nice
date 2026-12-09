# Reads in the CDS results from a larger-scale tesselation of 120x120 subarrays across the
# 2048x2048 MCT detector (four corners, plus a horizontal and a vertical strip through the
# center), taken 2026-11-10. Makes
#   1.) per-tile CDS plots (as in 20261103_cds_9_regions.py), with bad pixels overplotted in red
#   2.) a map of the full detector showing where each tile is (red borders)
#   3.) a map of the full detector showing the bad pixels in red, with the number per tile
#   4.) bar plots of the median CDS along the horizontal and vertical strips
#   5.) an estimate of the read noise from differences of pairs of tiles, and its CDF, with the
#       steps in the CDF attributed to the tiles that cause them
#
# Tile coordinates are from the 'MCT Subarray Tiles' sheet; directory names are from log_20261110.txt
#
# Temps during acquisition: H2RG 60 K, Inner Sanctum 61 K, ASIC 85 K, Rad shield 163 K

import itertools
import os
from typing import Any

from astropy.io import fits
from astropy.visualization import ZScaleInterval
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
import ipdb

# 'science' frames
data_dir_parent = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
                   'nice/mct_detector/troubleshooting/20261110_larger_scale_tesselation_of_detector/')

# name of the CDS frame within each acquisition directory
cds_file_rel_path = os.path.join('Result', 'CDSResult.fits')

# directory to write plots to
dir_write = './output_20261110_tiles/'

# size of the full detector array (pix)
n_pix_det = 2048

# number of rows/cols trimmed from the (low, high) edges of each tile, since the edges usually
# have a different response (same as [1:-2, 1:-2] in 20261103_cds_9_regions.py); set to (0, 0) for none
trim = (5, 5)

# outlier threshold for bad pixels
n_sigma_bad = 5

# number of pairs of different tiles to use for the read noise estimate, and the random seed
# for choosing them (so the result is reproducible)
n_pairs_read_noise = 'all'
seed_read_noise = 0

# a tile counts as an outlier in the read noise if the median over all the pairs it is in is
# more than this factor times the median over all pairs
factor_outlier_read_noise = 1.5

# --- tile definitions ---
# tiles[name] = (subdir, x_start, x_stop, y_start, y_stop); coordinates are inclusive, from the
# spreadsheet. They are treated here as 0-indexed detector pixel coordinates (max is 2047).

tile_size = 120

_strip_starts = [1, 121, 242, 362, 483, 603, 723, 844, 964, 1085, 1205, 1326, 1446, 1567, 1687, 1808, 1928]
_strip_center = (964, 1083)  # each strip runs through these coordinates in the other axis

# data along horizontal strip
_h_subdirs = ['20261110141259', '20261110141340', '20261110141521', '20261110141557',
              '20261110141636', '20261110141721', '20261110141755', '20261110141827',
              '20261110141916',  # H9 (center)
              '20261110142002', '20261110142040', '20261110142122', '20261110142216',
              '20261110142253', '20261110142331', '20261110142419', '20261110142508']

# data along vertical strip
_v_subdirs = ['20261110142633', '20261110142722', '20261110142837', '20261110142928',
              '20261110143008', '20261110143059', '20261110143143', '20261110143157',
              None,  # V9 is the center tile, which is already defined as H9
              '20261110143306', '20261110143511', '20261110143404', '20261110143548',
              '20261110143628', '20261110143710', '20261110143801', '20261110143857']

# tile definitions
tiles = {}
tiles['C1'] = ('20261110130258', 1, 120, 1, 120)            # lower-left
tiles['C2'] = ('20261110130158', 1928, 2047, 1, 120)        # lower-right
tiles['C3'] = ('20261110141118', 1, 120, 1928, 2047)        # upper-left
tiles['C4'] = ('20261110141206', 1928, 2047, 1928, 2047)    # upper-right
for i, (start, subdir) in enumerate(zip(_strip_starts, _h_subdirs), start=1):
    tiles[f'H{i}'] = (subdir, start, start + tile_size - 1, _strip_center[0], _strip_center[1])
for i, (start, subdir) in enumerate(zip(_strip_starts, _v_subdirs), start=1):
    if subdir is None:
        continue  # center tile (H9)
    tiles[f'V{i}'] = (subdir, _strip_center[0], _strip_center[1], start, start + tile_size - 1)

names_corners = [f'C{i}' for i in range(1, 5)]
names_horiz = [f'H{i}' for i in range(1, 18)]
# the vertical strip passes through the center tile, which is H9
names_vert = [f'V{i}' if i != 9 else 'H9' for i in range(1, 18)]


def find_read_noise(N_pairs, seed=0):
    '''
    Read in N_pairs pairs of different tiles, trim them, apply the bad pixel mask,
    and find the read noise by taking the remaining pixels and finding
    sigma_read = stdev(frame_1 - frame_2) / np.sqrt(2)

    The pairs are drawn at random (without repetition) from all unordered pairs of
    distinct tiles. Pass N_pairs='all' to use every such pair. A pixel is used only
    if it is finite and not flagged as bad in either tile of the pair.

    INPUTS:
    N_pairs (int or 'all'): number of pairs of tiles to use, or 'all' for every pair
    seed (int): seed for the random choice of pairs; unused when N_pairs is 'all'

    OUTPUTS:
    sigma_read_array (ndarray[float]): read noise (ADU) from each pair
    pair_names (list[tuple[str, str]]): the tile names of each pair, in the same order
    '''

    all_pairs = list(itertools.combinations(tiles.keys(), 2))
    if N_pairs == 'all' or N_pairs >= len(all_pairs):
        if N_pairs != 'all' and N_pairs > len(all_pairs):
            print(f'  Requested {N_pairs} pairs, but there are only {len(all_pairs)}; using all of them')
        pair_names = all_pairs
    else:
        rng = np.random.default_rng(seed)
        idx_pairs = rng.choice(len(all_pairs), size=N_pairs, replace=False)
        pair_names = [all_pairs[i] for i in idx_pairs]

    # a tile can appear in more than one pair; keep each tile's trimmed frame and bad pixel
    # mask after the first use, so it is not read from disk and masked again
    cache = {}
    def get_tile(name):
        if name not in cache:
            cds = read_cds_result(os.path.join(data_dir_parent, tiles[name][0]), trim=trim)
            _, mask_bad, _ = find_bad_pixels(cds, n_sigma=n_sigma_bad)
            cache[name] = (cds, mask_bad)
        return cache[name]

    sigma_read_array = []
    pair_names_used = []
    for name_1, name_2 in pair_names:
        frame_1, mask_1 = get_tile(name_1)
        frame_2, mask_2 = get_tile(name_2)

        if frame_1.shape != frame_2.shape:
            print(f'  Skipping pair ({name_1}, {name_2}): shapes {frame_1.shape} and {frame_2.shape} differ')
            continue

        # keep pixels that are finite and good in both tiles
        good = ~mask_1 & ~mask_2 & np.isfinite(frame_1) & np.isfinite(frame_2)
        diff = frame_1[good] - frame_2[good]

        sigma_read = np.std(diff) / np.sqrt(2)
        sigma_read_array.append(sigma_read)
        pair_names_used.append((name_1, name_2))
        print(f'  pair ({label_for_tile(name_1)}, {label_for_tile(name_2)}): '
              f'{np.sum(good)} good pix, sigma_read = {sigma_read:.2f} ADU')

    # pair_names_used stays aligned with sigma_read_array even if a pair was skipped
    return np.array(sigma_read_array), pair_names_used


def attribute_read_noise_steps(sigma_read_array, pair_names, factor_outlier=1.5):
    '''
    Find the tiles that cause the steps in the read noise CDF.

    A tile whose own pixel-to-pixel spread is much larger than the others dominates every
    pair it is in, so all of its pairs land at about the same value and make one step in
    the CDF (of height ~ (number of tiles - 1) / number of pairs). This takes the median of
    the read noise over all the pairs each tile is in, flags tiles whose median is more than
    factor_outlier times the median over all pairs, and assigns each pair to the outlier tile
    that dominates it (pairs of two outlier tiles get both names).

    INPUTS:
    sigma_read_array (ndarray[float]): read noise (ADU) from each pair
    pair_names (list[tuple[str, str]]): the tile names of each pair, in the same order
    factor_outlier (float): threshold for a tile to count as an outlier

    OUTPUTS:
    pair_labels (list[str or None]): for each pair, the outlier tile(s) responsible for it,
        or None if neither tile is an outlier
    outlier_tiles (list[str]): outlier tile names, from highest to lowest per-tile median
    '''

    median_all = np.median(sigma_read_array)

    # read noise values of all the pairs each tile is in
    vals_per_tile = {name: [] for name in tiles}
    for val, (name_1, name_2) in zip(sigma_read_array, pair_names):
        vals_per_tile[name_1].append(val)
        vals_per_tile[name_2].append(val)
    median_per_tile = {name: np.median(v) for name, v in vals_per_tile.items() if len(v) > 0}

    outlier_tiles = sorted([n for n, m in median_per_tile.items() if m > factor_outlier * median_all],
                           key=lambda n: median_per_tile[n], reverse=True)

    print(f'\nPer-tile median of read noise over the pairs each tile is in '
          f'(median over all pairs = {median_all:.1f} ADU; outliers > {factor_outlier} x that):')
    for name in sorted(median_per_tile, key=lambda n: median_per_tile[n], reverse=True):
        flag = '  <-- outlier' if name in outlier_tiles else ''
        print(f'  {label_for_tile(name):6s} {median_per_tile[name]:9.1f} ADU{flag}')

    # assign each pair to the outlier tile(s) in it
    pair_labels = []
    for name_1, name_2 in pair_names:
        in_pair = [n for n in (name_1, name_2) if n in outlier_tiles]
        if len(in_pair) == 0:
            pair_labels.append(None)
        elif len(in_pair) == 1:
            pair_labels.append(label_for_tile(in_pair[0]))
        else:
            pair_labels.append(' + '.join(label_for_tile(n) for n in in_pair))

    # summary of each step: which tile(s), how many pairs, and where they sit in read noise
    print('\nSteps in the read noise CDF, by the tile(s) causing them:')
    labels_unique = sorted(set(l for l in pair_labels if l is not None),
                           key=lambda l: np.median([v for v, pl in zip(sigma_read_array, pair_labels) if pl == l]))
    for label in labels_unique:
        vals = np.array([v for v, pl in zip(sigma_read_array, pair_labels) if pl == label])
        print(f'  {label:14s} {len(vals):4d} pairs, read noise {np.min(vals):8.1f} - {np.max(vals):8.1f} ADU '
              f'(median {np.median(vals):.1f})')

    return pair_labels, outlier_tiles


def plot_read_noise_cdf(sigma_read_array, file_name_write=None, pair_labels=None):
    '''
    Plot the empirical cumulative distribution function of the read noise values from the
    pairs of tiles, with a vertical line at the median. If pair_labels is given, the pairs
    involving each outlier tile are overplotted in their own color.

    INPUTS:
    sigma_read_array (ndarray[float]): read noise (ADU) from each pair of tiles
    file_name_write (str or None): file to write the plot to; the plot is displayed if None
    pair_labels (list[str or None] or None): for each pair, the outlier tile(s) responsible
        for it, or None (from attribute_read_noise_steps)

    OUTPUTS:
    None (saves a plot, or displays it if file_name_write is None)
    '''

    # empirical CDF: fraction of pairs with read noise <= each sorted value
    idx_sort = np.argsort(sigma_read_array)
    x_sorted = np.asarray(sigma_read_array)[idx_sort]
    cdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    median_read = np.median(sigma_read_array)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.step(x_sorted, cdf, where='post', color='tab:blue', linewidth=2)
    ax.axvline(median_read, color='red', linestyle='--', linewidth=1.5,
               label=f'median = {median_read:.2f} ADU')

    # color the points of each step by the tile(s) responsible for it
    if pair_labels is not None:
        labels_sorted = [pair_labels[i] for i in idx_sort]
        labels_unique = [l for l in dict.fromkeys(labels_sorted) if l is not None]
        colors = plt.get_cmap('tab10')
        for i_label, label in enumerate(labels_unique):
            sel = np.array([l == label for l in labels_sorted])
            ax.scatter(x_sorted[sel], cdf[sel], s=12, color=colors(i_label % 10), zorder=3,
                       label=f'{label} ({np.sum(sel)} pairs)')

    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Read noise, std(frame_1 - frame_2) / sqrt(2) (ADU)')
    ax.set_ylabel('Cumulative fraction of pairs')
    ax.set_title(f'CDF of read noise from {len(sigma_read_array)} pairs of tiles')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    plt.tight_layout()

    if file_name_write is not None:
        plt.savefig(file_name_write)
        plt.close()
    else:
        plt.show()


def find_bad_pixels(cds, n_sigma=5):
    '''
    Identify bad pixels in a CDS image as the union of pixels with negative values and
    pixels more than +-n_sigma*sigma from the median. Sigma is 1.4826 * MAD, so the
    bad pixels do not inflate the threshold.

    INPUTS:
    cds (ndarray[float]): 2D CDS image
    n_sigma (float): outlier threshold in units of sigma

    OUTPUTS:
    frac_bad (float): fraction (0 to 1) of finite pixels that are bad
    mask (ndarray[bool]): True where a pixel is bad
    sigma (float): robust sigma (1.4826 * MAD)
    '''

    med = np.nanmedian(cds)
    # 1.4826 * MAD = sigma for Gaussian noise
    sigma = 1.4826 * np.nanmedian(np.abs(cds - med))

    mask_negative = cds < 0
    mask_outlier = np.abs(cds - med) > n_sigma * sigma
    mask = mask_negative | mask_outlier

    n_finite = np.sum(np.isfinite(cds))
    frac_bad = np.sum(mask) / n_finite

    print(f'  robust sigma = {sigma:.2f}; negative: {np.sum(mask_negative)} pix; '
          f'beyond +-{n_sigma} sigma: {np.sum(mask_outlier)} pix; '
          f'union: {np.sum(mask)} of {n_finite} pix (fraction {frac_bad:.5f})')

    return frac_bad, mask, sigma


def annotate_red(ax, name_tile, median_val):
    '''
    Write the tile name and median value in large red lettering, on a white
    background, in the upper-left of the axes

    INPUTS:
    ax (Axes): axes to annotate
    name_tile (str): tile name
    median_val (float): median CDS of the tile (ADU)

    OUTPUTS:
    None
    '''
    ax.text(0.03, 0.95, f'Tile {name_tile}\nmedian = {median_val:.1f}',
            transform=ax.transAxes, color='red', fontsize=20, fontweight='bold',
            va='top', ha='left',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, boxstyle='round,pad=0.3'))


def read_cds_result(input_dir, trim):
    '''
    Read in the CDSResult.fits frame in an acquisition directory and trim the edges

    INPUTS:
    input_dir (str): acquisition directory (containing Result/CDSResult.fits)
    trim (tuple[int, int]): (lo, hi) rows and columns to drop from the low and high edges

    OUTPUTS:
    cds (ndarray[float]): trimmed CDS image
    '''

    file_name = os.path.join(input_dir, cds_file_rel_path)
    print(f'  reading {file_name}')

    # cast to float so that unsigned-int detector data doesn't cause problems downstream
    cds = np.squeeze(fits.getdata(file_name)).astype(np.float64)

    lo, hi = trim
    cds = cds[lo:cds.shape[0] - hi, lo:cds.shape[1] - hi]

    return cds

'''
def get_zscale_limits_all_data(file_name_list, mask_bad, trim):
    """
    Read in all the CDS subarrays, mask bad pixels, and get ONE ZScale limits for all the data
    together.

    INPUTS:
    file_name_list (list[str]): list of file names to read in
    mask_bad (ndarray[bool]): 2D boolean array, True where a pixel is bad
    trim (tuple[int, int]): (lo, hi) rows and columns to drop from the low and high edges

    OUTPUTS:
    vmin, vmax (tuple[float, float]): minimum values for the color scale (Zscale)
    """

    cds_all = []
    for file_name in file_name_list:
        # read file and trim
        cds = read_cds_result(file_name, trim)
        # mask bad pixels
        cds = np.ma.masked_where(mask_bad, cds)
        cds_all.append(cds)
    cds_all = np.concatenate(cds_all)

    vmin, vmax = ZScaleInterval().get_limits(cds_all[np.isfinite(cds_all)])

    return vmin, vmax
'''


def plot_tile(cds, mask_bad, name_tile, title_plot, file_name_write, sigma_mad, frac_bad, vmin, vmax):
    '''
    Plot of the CDS image of one tile (ZScale stretch) with the column-median profile along
    the top and the row-median profile along the right side; bad pixels are overplotted in red

    INPUTS:
    cds (ndarray[float]): 2D CDS image
    mask_bad (ndarray[bool]): 2D boolean array, True where a pixel is bad
    name_tile (str): tile name
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to
    sigma_mad (float): robust sigma (1.4826 * MAD)
    frac_bad (float): fraction of bad pixels
    vmin (float): minimum values for the color scale (Zscale)
    vmax (float): maximum values for the color scale (Zscale)

    OUTPUTS:
    None (saves a plot)
    '''

    median_cds = np.nanmedian(cds)

    row_profile = np.nanmedian(cds, axis=1)  # one value per row (y)
    col_profile = np.nanmedian(cds, axis=0)  # one value per column (x)

    #vmin, vmax = ZScaleInterval().get_limits(cds[np.isfinite(cds)])

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cds, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
    # bad pixels in red
    ax.imshow(np.ma.masked_where(~mask_bad, mask_bad), origin='lower',
              cmap=ListedColormap(['red']), interpolation='nearest')
    annotate_red(ax, name_tile, median_cds)
    ax.set_xlabel('x (pix, within tile)')
    ax.set_ylabel('y (pix, within tile)')

    divider = make_axes_locatable(ax)
    ax_col = divider.append_axes('top', size='25%', pad=0.1, sharex=ax)
    ax_row = divider.append_axes('right', size='25%', pad=0.1, sharey=ax)
    ax_cbar = divider.append_axes('bottom', size='4%', pad=0.6)

    ax_col.plot(np.arange(len(col_profile)), col_profile, color='tab:blue', linewidth=4)
    ax_col.axhline(median_cds, color='gray', linestyle='--', linewidth=0.8)
    ax_col.set_ylabel('Col. median\n(ADU)')
    ax_col.tick_params(labelbottom=False)

    ax_row.plot(row_profile, np.arange(len(row_profile)), color='tab:blue', linewidth=4)
    ax_row.axvline(median_cds, color='gray', linestyle='--', linewidth=0.8)
    ax_row.set_xlabel('Row median\n(ADU)')
    ax_row.tick_params(labelleft=False)

    fig.colorbar(im, cax=ax_cbar, orientation='horizontal', label='ADU (CDSResult)')

    ax_col.set_title(title_plot + '\n'
                     f'median = {median_cds:.1f}, std = {np.nanstd(cds):.1f}, '
                     f'MAD sigma = {sigma_mad:.1f}, bad (red) = {np.sum(mask_bad)} pix '
                     f'({100. * frac_bad:.3f}%)')

    plt.savefig(file_name_write)
    plt.close()


def make_bar_plot(array, tick_labels, std_array=None, file_name_write=None,
                  ylabel='Median CDS (ADU)', title='Median CDS per tile', xlabel='Tile',
                  bar_label_fcn=lambda val: f'{val:.1f}', frac_bad_array=None,
                  std_array_2=None, std_label='MAD sigma', std_label_2='np.std'):
    '''
    Make a bar plot of a per-tile quantity, one bar per tile

    INPUTS:
    array (list[float]): value for each tile (median CDS, number of bad pixels, ...)
    tick_labels (list[str]): tile names, in plotting order
    std_array (list[float] or None): error bars; omitted if None
    file_name_write (str or None): file to write the plot to; the plot is displayed if None
    ylabel (str): y-axis label
    title (str): plot title
    xlabel (str): x-axis label
    bar_label_fcn (callable): maps a bar's value to the string printed above it
    frac_bad_array (list[float] or None): fraction (0 to 1) of bad pixels per tile;
        printed above each bar as a percentage if given
    std_array_2 (list[float] or None): second set of error bars, offset in x from the first
    std_label (str): legend label for std_array
    std_label_2 (str): legend label for std_array_2

    OUTPUTS:
    None (saves a plot, or displays it if file_name_write is None)
    '''

    x_pos = np.arange(len(array))

    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(array)), 5))
    ax.bar(x_pos, array, color='tab:blue', edgecolor='black')

    # error bars; if there are two sets, offset them slightly in x so they don't overlap
    dx = 0.12 if std_array_2 is not None else 0.
    if std_array is not None:
        ax.errorbar(x_pos - dx, array, yerr=std_array, fmt='none',
                    ecolor='tab:orange', elinewidth=2, capsize=4, label=std_label)
    if std_array_2 is not None:
        ax.errorbar(x_pos + dx, array, yerr=std_array_2, fmt='none',
                    ecolor='black', elinewidth=2, capsize=4, label=std_label_2)
        ax.legend()

    # label each bar with its value (and bad-pixel percentage, if given)
    for i, (x, val) in enumerate(zip(x_pos, array)):

        label = bar_label_fcn(val)
        if frac_bad_array is not None:
            label += f'\n{100. * frac_bad_array[i]:.1f}% bad'

        # place the label beyond the end of the larger error bar, if there is one
        err_1 = std_array[i] if std_array is not None else 0.
        err_2 = std_array_2[i] if std_array_2 is not None else 0.
        err = max(err_1, err_2)
        y_label = val + err if val >= 0 else val - err

        ax.annotate(label, xy=(x, y_label), xytext=(0, 3 if val >= 0 else -3),
                    textcoords='offset points', ha='center',
                    va='bottom' if val >= 0 else 'top', fontsize=7)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(y=0.15)  # headroom so the labels aren't clipped
    plt.tight_layout()

    if file_name_write is not None:
        plt.savefig(file_name_write)
        plt.close()
    else:
        plt.show()


def tile_footprint(name):
    '''
    Get absolute detector coordinates of the trimmed subarray

    INPUTS:
    name (str): tile name

    OUTPUTS:
    sl_y (slice): row slice into the 2048x2048 array
    sl_x (slice): column slice into the 2048x2048 array
    '''

    # get data dir string and coords
    _, x_start, x_stop, y_start, y_stop = tiles[name]

    # get the rows and columns to drop from the low and high edges
    lo, hi = trim

    # return absolute detector coordinates of the trimmed subarray
    return (slice(y_start + lo, y_stop + 1 - hi), slice(x_start + lo, x_stop + 1 - hi))


def label_for_tile(name):
    '''
    Label printed on a tile. The center tile (H9) is also V9.

    INPUTS:
    name (str): tile name

    OUTPUTS:
    label (str): 'H9/V9' for the center tile, otherwise the tile name
    '''
    return 'H9/V9' if name == 'H9' else name


def plot_tile_locations(mosaic, vmin, vmax, file_name_write=None):
    '''
    Show the location of each tile on the 2048x2048 detector, with red borders; the CDS data
    of each tile is shown within its border, on the same color scale as the per-tile plots

    INPUTS:
    mosaic (ndarray[float]): full-detector image, NaN where a pixel was not read out
    vmin (float): minimum value for the color scale (ZScale of the good pixels of all tiles)
    vmax (float): maximum value for the color scale (ZScale of the good pixels of all tiles)
    file_name_write (str or None): file to write the plot to; the plot is displayed if None

    OUTPUTS:
    None (saves a plot, or displays it if file_name_write is None)
    '''

    cmap = plt.get_cmap('gray').copy()
    cmap.set_bad(color='lightsteelblue')  # area not read out

    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(mosaic, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')

    for name, (_, x_start, x_stop, y_start, y_stop) in tiles.items():
        ax.add_patch(Rectangle((x_start - 0.5, y_start - 0.5), x_stop - x_start + 1, y_stop - y_start + 1,
                               fill=False, edgecolor='red', linewidth=1.2))
        ax.text(0.5 * (x_start + x_stop), 0.5 * (y_start + y_stop), label_for_tile(name),
                color='red', fontsize=7, fontweight='bold', ha='center', va='center',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.5))

    ax.set_xlim(-0.5, n_pix_det - 0.5)
    ax.set_ylim(-0.5, n_pix_det - 0.5)
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title('Detector response (2026-11-10 data)')
    # colorbar axes is the same height as the image axes
    cax = make_axes_locatable(ax).append_axes('right', size='3%', pad=0.15)
    fig.colorbar(im, cax=cax, label='CDSResult ADU (ZScale)')

    if file_name_write is not None:
        plt.savefig(file_name_write, dpi=200)
        plt.close()
    else:
        plt.show()


def plot_bad_pixel_map(mask_full, observed_full, n_bad_dict, file_name_write=None):
    '''
    Show the bad pixels (red) on the 2048x2048 detector, with the number of bad pixels in each tile

    INPUTS:
    mask_full (ndarray[bool]): True where a pixel is bad
    observed_full (ndarray[bool]): True where a pixel was read out (after trimming)
    n_bad_dict (dict[str, int]): tile name to number of bad pixels
    file_name_write (str or None): file to write the plot to; the plot is displayed if None

    OUTPUTS:
    None (saves a plot, or displays it if file_name_write is None)
    '''

    # RGB image: white = not read out; light gray = read out and good; red = bad
    rgb = np.ones((n_pix_det, n_pix_det, 3))
    rgb[observed_full] = [0.8, 0.8, 0.8]
    rgb[mask_full] = [1., 0., 0.]

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(rgb, origin='lower', interpolation='nearest')

    for name, (_, x_start, x_stop, y_start, y_stop) in tiles.items():
        ax.add_patch(Rectangle((x_start - 0.5, y_start - 0.5), x_stop - x_start + 1, y_stop - y_start + 1,
                               fill=False, edgecolor='black', linewidth=0.6))
        # number of bad pixels: just outside the tile, so it doesn't hide the red pixels
        if name.startswith('V') or name.startswith('C'):
            x_text, y_text, ha, va = x_stop + 15, 0.5 * (y_start + y_stop), 'left', 'center'
            if name in ('C2', 'C4'):
                x_text, ha = x_start - 15, 'right'
        else:
            x_text, y_text, ha, va = 0.5 * (x_start + x_stop), y_stop + 15, 'center', 'bottom'
            if int(name[1:]) % 2 == 0:  # alternate above/below to avoid crowding
                y_text, va = y_start - 15, 'top'
        ax.text(x_text, y_text, f'{label_for_tile(name)}: {n_bad_dict[name]}',
                fontsize=6, ha=ha, va=va, color='black')

    ax.set_xlim(-0.5, n_pix_det - 0.5)
    ax.set_ylim(-0.5, n_pix_det - 0.5)
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title(f'Bad pixels (red; negative, or beyond +-{n_sigma_bad} sigma) per tile\n'
                 f'total: {np.sum(mask_full)} of {np.sum(observed_full)} pix read out '
                 f'({100. * np.sum(mask_full) / np.sum(observed_full):.2f}%)')
    plt.tight_layout()

    if file_name_write is not None:
        # high dpi so individual bad pixels are visible
        plt.savefig(file_name_write, dpi=400)
        plt.close()
    else:
        plt.show()


def main():
    '''
    Read each tile, flag bad pixels, and write the per-tile plots, the full-detector maps,
    and the bar plots; then estimate the read noise from pairs of tiles, find which tiles
    cause the steps in its CDF, and plot the CDF

    INPUTS:
    None

    OUTPUTS:
    None (saves plots)
    '''

    os.makedirs(dir_write, exist_ok=True)

    results = {}  # tile name -> dict of results

    # read in dark
    file_name_dark_abs = (os.path.join('/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/',
                        'mct_detector/troubleshooting/baseline_frames_detector_good_cable/CDSReference/20261013150139/Result/CDSResult.fits'))

    # full-detector arrays into which the tiles are placed
    mosaic = np.full((n_pix_det, n_pix_det), np.nan)
    mask_full = np.zeros((n_pix_det, n_pix_det), dtype=bool)
    observed_full = np.zeros((n_pix_det, n_pix_det), dtype=bool)

    # first read in all the data and get the ZScale limits for all the data together
    cds_array_for_zscale = []
    for name, (subdir, x_start, x_stop, y_start, y_stop) in tiles.items():
        # read and trim
        cds = read_cds_result(os.path.join(data_dir_parent, subdir), trim=trim)
        # flag bad pixels
        frac_bad, mask_bad, sigma_mad = find_bad_pixels(cds, n_sigma=n_sigma_bad)

        # add only the good (finite, not bad) pixels to the array for the ZScale limits
        good = ~mask_bad & np.isfinite(cds)
        cds_array_for_zscale.append(cds[good])
    # set the ZScale limits for all the data together
    vmin, vmax = ZScaleInterval().get_limits(np.concatenate(cds_array_for_zscale))

    # loop over all the tiles and plot them
    for name, (subdir, x_start, x_stop, y_start, y_stop) in tiles.items():

        print(f'Tile {name} ({subdir}):')

        # read and trim
        cds = read_cds_result(os.path.join(data_dir_parent, subdir), trim=trim)
        # flag bad pixels
        frac_bad, mask_bad, sigma_mad = find_bad_pixels(cds, n_sigma=n_sigma_bad)

        # median and std of the CDS data, using only the good pixels
        #median_this = np.nanmedian(cds[~mask_bad & np.isfinite(cds)])
        #std_this = np.nanstd(cds[~mask_bad & np.isfinite(cds)])

        # include bad pixels
        median_this = np.nanmedian(cds)
        std_this = np.nanstd(cds)

        results[name] = {'median': median_this, 'std': std_this,
                         'sigma_mad': sigma_mad, 'frac_bad': frac_bad,
                         'n_bad': int(np.sum(mask_bad))}

        # save individual tile plots
        plot_tile(cds, mask_bad, name_tile=label_for_tile(name), title_plot=f'{label_for_tile(name)}: {subdir}',
                  file_name_write=os.path.join(dir_write, f'tile_{name}_{subdir}.png'),
                  sigma_mad=sigma_mad, frac_bad=frac_bad, vmin=vmin, vmax=vmax)

        # place into the full-detector arrays
        sl_y, sl_x = tile_footprint(name)
        expected_shape = (sl_y.stop - sl_y.start, sl_x.stop - sl_x.start)
        if cds.shape != expected_shape:
            print(f'  Warning: tile {name} has shape {cds.shape} after trimming, but its '
                  f'footprint is {expected_shape}; placing the overlapping part only')
            ny = min(cds.shape[0], expected_shape[0])
            nx = min(cds.shape[1], expected_shape[1])
            sl_y = slice(sl_y.start, sl_y.start + ny)
            sl_x = slice(sl_x.start, sl_x.start + nx)
            cds, mask_bad = cds[:ny, :nx], mask_bad[:ny, :nx]
        mosaic[sl_y, sl_x] = cds
        mask_full[sl_y, sl_x] = mask_bad
        observed_full[sl_y, sl_x] = True

    # --- full-detector maps ---
    plot_tile_locations(mosaic, vmin=vmin, vmax=vmax,
                        file_name_write=os.path.join(dir_write, 'detector_tile_locations.png'))
    plot_bad_pixel_map(mask_full, observed_full,
                       n_bad_dict={name: res['n_bad'] for name, res in results.items()},
                       file_name_write=os.path.join(dir_write, 'detector_bad_pixels.png'))

    # --- bar plots of median CDS along the strips ---
    for names_series, label_series, file_tag in [(names_horiz, 'horizontal strip (y = 964-1083)', 'horiz'),
                                                 (names_vert, 'vertical strip (x = 964-1083)', 'vert')]:
        make_bar_plot(array=[results[n]['median'] for n in names_series],
                      tick_labels=[label_for_tile(n) for n in names_series],
                      std_array=[results[n]['sigma_mad'] for n in names_series],
                      std_array_2=[results[n]['std'] for n in names_series],
                      std_label='MAD sigma', std_label_2='np.std',
                      frac_bad_array=[results[n]['frac_bad'] for n in names_series],
                      title=f'Median CDS along the {label_series}',
                      xlabel='Tile (left to right)' if file_tag == 'horiz' else 'Tile (bottom to top)',
                      file_name_write=os.path.join(dir_write, f'bar_median_{file_tag}.png'))

    # --- bar plot of number of bad pixels in every tile ---
    names_all = list(tiles.keys())  # each tile once (the center tile is H9 only)
    make_bar_plot(array=[results[n]['n_bad'] for n in names_all],
                  tick_labels=[label_for_tile(n) for n in names_all],
                  ylabel='Number of bad pixels',
                  title=f'Bad pixels per tile (negative, or beyond +-{n_sigma_bad} sigma)',
                  bar_label_fcn=lambda val: f'{val:.0f}',
                  file_name_write=os.path.join(dir_write, 'bar_n_bad_pixels.png'))

    # summary table
    print('\nTile   median     MAD_sigma  std        n_bad  frac_bad')
    for name in names_all:
        r = results[name]
        print(f'{label_for_tile(name):6s} {r["median"]:10.1f} {r["sigma_mad"]:10.1f} {r["std"]:10.1f} '
              f'{r["n_bad"]:6d} {r["frac_bad"]:.5f}')

    # --- read noise from differences of pairs of tiles ---
    print(f'\nRead noise from {n_pairs_read_noise} pairs of tiles:')
    sigma_read_array, pair_names = find_read_noise(n_pairs_read_noise, seed=seed_read_noise)
    print(f'Read noise: median = {np.median(sigma_read_array):.2f} ADU, '
          f'mean = {np.mean(sigma_read_array):.2f} ADU, '
          f'std across pairs = {np.std(sigma_read_array):.2f} ADU '
          f'({len(sigma_read_array)} pairs)')

    # which tiles cause the steps in the CDF
    pair_labels, outlier_tiles = attribute_read_noise_steps(sigma_read_array, pair_names,
                                                            factor_outlier=factor_outlier_read_noise)
    plot_read_noise_cdf(sigma_read_array, pair_labels=pair_labels,
                        file_name_write=os.path.join(dir_write, 'read_noise_cdf.png'))


if __name__ == '__main__':
    main()
