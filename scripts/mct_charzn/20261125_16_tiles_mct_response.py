# Reads in the up-the-ramp reads of 16 tiles (512x512 windows, T1-T16) that together cover the
# 2048x2048 MCT detector, taken 2026-11-25, and fuses them into full-detector frames: fused read k
# is made of read k of each tile. (Each tile has its own ramp, so read k of different tiles was
# taken at a different absolute time, but at the same time since the start of its ramp.) Then, as in
# 20261125_full_frames_mct_response.py, it
#   1.) identifies bad pixels from the difference of the first two fused reads (read 2 - read 1),
#       using the same criterion as 20261110_cds_tiles_tesselation.py (negative, or beyond
#       +-n_sigma*sigma, with the median and sigma taken over the whole fused array)
#   2.) masks the bad pixels and a margin of width edge_margin pixels around the edges of the array
#   3.) plots the median (and mean) of the remaining 'good' pixels as a function of readout, for the
#       whole array and for each tile
#   4.) makes maps of the read 2 - read 1 frame and of the mask (bad pixels in red, edge margin in blue)
#   5.) fits a line to the first n_reads_slope reads of every pixel, and maps the slopes with the
#       bad pixels and edge margin masked
#   6.) for each N in n_reads_slope_series, fits a line to the first N reads of every pixel, and
#       maps the slopes with nothing masked
# The tile borders are drawn on all the maps.
#
# Tile coordinates are from the tiling table; directory names are from log_20261125.txt.
# Pixels not covered by any tile (row 0 and column 0) are NaN.
#
# Temps during acquisition (log_20261125.txt): H2RG 88 K, Inner Sanctum 89 K, ASIC 118 K, Rad shield 189 K

import glob
import os
import re

from astropy.io import fits
from astropy.visualization import ZScaleInterval
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
import ipdb

# parent directory under which the tile directories are searched for (recursively, by name)
data_dir_parent = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
                   'nice/mct_detector/troubleshooting/')

# glob pattern of the read files, and regex to get (ramp, group, read) from a file name
read_file_pattern = 'H2RG*_R*_M*_N*.fits'
read_file_regex = r'_R(\d+)_M(\d+)_N(\d+)\.fits$'

# directory to write plots to, and the tag in the names of the plot files
dir_write = './output_20261125_16_tiles/'
tag = '20261125_16_tiles'

# size of the full detector array (pix)
n_pix_det = 2048

# width (pix) of the margin around the edges of the array that is masked
edge_margin = 5

# outlier threshold for bad pixels
n_sigma_bad = 5

# number of reads, from the start of the ramp, that the slope of each pixel is fit to for
# the masked slope map (None = all reads)
n_reads_slope = 6

# numbers of reads, from the start of the ramp, to fit slopes to for the unmasked slope maps
# (one map per value)
n_reads_slope_series = list(range(2, 7))

# time between reads (s); if None, the x-axis of the time series is the read number, and
# slopes are in ADU/read
t_frame = None

# --- tile definitions ---
# tiles[name] = (subdir, x_start, x_stop, y_start, y_stop); coordinates are inclusive, from the
# tiling table. They are treated here as 0-indexed detector pixel coordinates (max is 2047).
tiles = {
    'T1':  ('20261125082404',    1,  511,    1,  511),   # row 1 (bottom)
    'T2':  ('20261125082537',  512, 1023,    1,  511),
    'T3':  ('20261125082710', 1024, 1535,    1,  511),
    'T4':  ('20261125082814', 1536, 2047,    1,  511),
    'T5':  ('20261125082923',    1,  511,  512, 1023),   # row 2
    'T6':  ('20261125083028',  512, 1023,  512, 1023),
    'T7':  ('20261125083139', 1024, 1535,  512, 1023),
    'T8':  ('20261125083254', 1536, 2047,  512, 1023),
    'T9':  ('20261125083403',    1,  511, 1024, 1535),   # row 3
    'T10': ('20261125083510',  512, 1023, 1024, 1535),
    'T11': ('20261125083629', 1024, 1535, 1024, 1535),
    'T12': ('20261125083744', 1536, 2047, 1024, 1535),
    'T13': ('20261125083846',    1,  511, 1536, 2047),   # row 4 (top)
    'T14': ('20261125083941',  512, 1023, 1536, 2047),
    'T15': ('20261125084040', 1024, 1535, 1536, 2047),
    'T16': ('20261125084142', 1536, 2047, 1536, 2047),
}


def ramp_group_read(file_name):
    '''
    Get the (ramp, group, read) numbers from a file name, so that files sort numerically

    INPUTS:
    file_name (str): e.g. 'H2RG_R01_M02_N12.fits'

    OUTPUTS:
    (tuple[int, int, int]): e.g. (1, 2, 12)
    '''
    return tuple(int(x) for x in re.search(read_file_regex, file_name).groups())


def find_tile_reads(subdir):
    '''
    Find the directory with a given name under data_dir_parent, and the reads within it

    INPUTS:
    subdir (str): name of the acquisition directory (e.g. '20261125082404')

    OUTPUTS:
    file_list (list[str]): read file names, sorted by (ramp, group, read)
    '''

    matches = [d for d in glob.glob(os.path.join(data_dir_parent, '**', subdir), recursive=True)
               if os.path.isdir(d)]
    if len(matches) == 0:
        raise FileNotFoundError(f'No directory named {subdir} found under {data_dir_parent}')
    if len(matches) > 1:
        print(f'  Warning: {len(matches)} directories named {subdir}; using {matches[0]}')
    dir_tile = matches[0]

    file_list = glob.glob(os.path.join(dir_tile, '**', read_file_pattern), recursive=True)
    file_list = sorted([f for f in file_list if re.search(read_file_regex, f)], key=ramp_group_read)
    print(f'  {subdir}: {len(file_list)} reads in {dir_tile}')

    return file_list


def read_frame(file_name):
    '''
    Read in one frame as float

    INPUTS:
    file_name (str): FITS file

    OUTPUTS:
    frame (ndarray[float]): 2D frame
    '''
    # cast to float so that unsigned-int detector data doesn't cause problems downstream
    return np.squeeze(fits.getdata(file_name)).astype(np.float64)


def tile_footprint(name):
    '''
    Get absolute detector coordinates of a tile

    INPUTS:
    name (str): tile name

    OUTPUTS:
    sl_y (slice): row slice into the 2048x2048 array
    sl_x (slice): column slice into the 2048x2048 array
    '''
    _, x_start, x_stop, y_start, y_stop = tiles[name]
    return slice(y_start, y_stop + 1), slice(x_start, x_stop + 1)


def make_fused_read(tile_reads, i_read, warned):
    '''
    Fuse read i_read of every tile into one full-detector frame

    If a tile's frame is a full 2048x2048 frame, the tile's footprint is cut out of it;
    otherwise the frame is taken to be the window itself. If the window's shape differs from
    the footprint, only the overlapping part (from the lower-left corner) is placed.

    INPUTS:
    tile_reads (dict[str, list[str]]): tile name -> sorted read file names
    i_read (int): index of the read (0 = first read)
    warned (set[str]): tile names already warned about a shape mismatch; updated in place

    OUTPUTS:
    mosaic (ndarray[float]): 2048x2048 frame, NaN where no tile covers a pixel
    '''

    mosaic = np.full((n_pix_det, n_pix_det), np.nan)

    for name, file_list in tile_reads.items():
        frame = read_frame(file_list[i_read])
        sl_y, sl_x = tile_footprint(name)
        expected_shape = (sl_y.stop - sl_y.start, sl_x.stop - sl_x.start)

        if frame.shape == (n_pix_det, n_pix_det):
            frame = frame[sl_y, sl_x]
        elif frame.shape != expected_shape:
            if name not in warned:
                print(f'  Warning: tile {name} has shape {frame.shape}, but its footprint is '
                      f'{expected_shape}; placing the overlapping part only')
                warned.add(name)
            ny = min(frame.shape[0], expected_shape[0])
            nx = min(frame.shape[1], expected_shape[1])
            sl_y = slice(sl_y.start, sl_y.start + ny)
            sl_x = slice(sl_x.start, sl_x.start + nx)
            frame = frame[:ny, :nx]

        mosaic[sl_y, sl_x] = frame

    return mosaic


def find_bad_pixels(cds, n_sigma=5, mask_ignore=None):
    '''
    Identify bad pixels in a CDS image as the union of pixels with negative values and
    pixels more than +-n_sigma*sigma from the median. Sigma is 1.4826 * MAD, so the
    bad pixels do not inflate the threshold.

    INPUTS:
    cds (ndarray[float]): 2D CDS image
    n_sigma (float): outlier threshold in units of sigma
    mask_ignore (ndarray[bool] or None): True where pixels are left out of the median and
        MAD, and are not counted (e.g. the edge margin)

    OUTPUTS:
    frac_bad (float): fraction (0 to 1) of finite, non-ignored pixels that are bad
    mask (ndarray[bool]): True where a pixel is bad (always False where mask_ignore is True)
    sigma (float): robust sigma (1.4826 * MAD)
    '''

    if mask_ignore is None:
        mask_ignore = np.zeros(cds.shape, dtype=bool)
    use = ~mask_ignore & np.isfinite(cds)

    med = np.median(cds[use])
    # 1.4826 * MAD = sigma for Gaussian noise
    sigma = 1.4826 * np.median(np.abs(cds[use] - med))

    mask_negative = (cds < 0) & use
    mask_outlier = (np.abs(cds - med) > n_sigma * sigma) & use
    mask = mask_negative | mask_outlier

    n_use = np.sum(use)
    frac_bad = np.sum(mask) / n_use

    print(f'  median = {med:.2f}, robust sigma = {sigma:.2f}; negative: {np.sum(mask_negative)} pix; '
          f'beyond +-{n_sigma} sigma: {np.sum(mask_outlier)} pix; '
          f'union: {np.sum(mask)} of {n_use} pix (fraction {frac_bad:.5f})')

    return frac_bad, mask, sigma


def edge_mask(shape, margin):
    '''
    Mask of a margin around the edges of an array

    INPUTS:
    shape (tuple[int, int]): shape of the array
    margin (int): width of the margin (pix)

    OUTPUTS:
    mask (ndarray[bool]): True within margin pixels of an edge
    '''
    mask = np.ones(shape, dtype=bool)
    if margin > 0:
        mask[margin:-margin, margin:-margin] = False
    else:
        mask[:] = False
    return mask


def slope_from_sums(n, sum_x, sum_xx, sum_y, sum_xy):
    '''
    Least-squares slope of every pixel from running sums over the reads,
        slope = (N * sum(x*y) - sum(x) * sum(y)) / (N * sum(x^2) - sum(x)^2)

    INPUTS:
    n (int): number of reads in the sums
    sum_x (float): sum of x (read number or time) over the reads
    sum_xx (float): sum of x^2 over the reads
    sum_y (ndarray[float]): 2D sum of the frames
    sum_xy (ndarray[float]): 2D sum of x times the frames

    OUTPUTS:
    slope (ndarray[float]): 2D array of slopes
    '''
    return (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)


def draw_tile_borders(ax, color='cyan'):
    '''
    Draw the border and name of every tile on a full-detector map

    INPUTS:
    ax (Axes): axes to draw on
    color (str): color of the borders and labels

    OUTPUTS:
    None
    '''
    for name, (_, x_start, x_stop, y_start, y_stop) in tiles.items():
        ax.add_patch(Rectangle((x_start - 0.5, y_start - 0.5), x_stop - x_start + 1, y_stop - y_start + 1,
                               fill=False, edgecolor=color, linewidth=0.8))
        ax.text(x_start + 15, y_stop - 15, name, color=color, fontsize=9, fontweight='bold',
                ha='left', va='top')


def plot_cds_and_mask(cds, mask_bad, mask_edge, title_plot, file_name_write):
    '''
    Side-by-side maps of the CDS frame used to find bad pixels (ZScale of the good pixels)
    and of the mask (bad pixels in red, edge margin in blue, not covered by a tile in white)

    INPUTS:
    cds (ndarray[float]): 2D CDS image (read 2 - read 1)
    mask_bad (ndarray[bool]): True where a pixel is bad
    mask_edge (ndarray[bool]): True within the edge margin
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to

    OUTPUTS:
    None (saves a plot)
    '''

    good = ~mask_bad & ~mask_edge & np.isfinite(cds)
    vmin, vmax = ZScaleInterval().get_limits(cds[good])

    fig, axs = plt.subplots(1, 2, figsize=(20, 10))

    cmap = plt.get_cmap('gray').copy()
    cmap.set_bad(color='white')  # not covered by a tile
    im = axs[0].imshow(np.ma.masked_invalid(cds), origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest')
    axs[0].set_title(f'Read 2 - read 1, ZScale of good pixels\n'
                     f'median of good pixels = {np.median(cds[good]):.1f} ADU')
    cax = make_axes_locatable(axs[0]).append_axes('right', size='3%', pad=0.15)
    fig.colorbar(im, cax=cax, label='ADU')

    # RGB image: light gray = good; red = bad; blue = edge margin; white = not covered
    rgb = np.full(cds.shape + (3,), 0.8)
    rgb[~np.isfinite(cds)] = [1., 1., 1.]
    rgb[mask_bad] = [1., 0., 0.]
    rgb[mask_edge] = [0.3, 0.3, 1.]
    axs[1].imshow(rgb, origin='lower', interpolation='nearest')
    axs[1].set_title(f'Bad pixels (red; negative, or beyond +-{n_sigma_bad} sigma in read 2 - read 1): '
                     f'{np.sum(mask_bad)} pix ({100. * np.sum(mask_bad) / np.sum(~mask_edge):.2f}% of non-edge)\n'
                     f'edge margin (blue): {edge_margin} pix wide')

    for ax in axs:
        draw_tile_borders(ax, color='cyan' if ax is axs[0] else 'black')
        ax.set_xlim(-0.5, n_pix_det - 0.5)
        ax.set_ylim(-0.5, n_pix_det - 0.5)
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')
    fig.suptitle(title_plot)
    plt.tight_layout()

    # high dpi so individual bad pixels are visible
    plt.savefig(file_name_write, dpi=200)
    plt.close()


def plot_slopes(slope, mask_good, slope_unit, title_plot, file_name_write, show_masked=True):
    '''
    Map of the fitted slope up the ramp of every pixel, with the tile borders. The color scale
    is the ZScale of the good pixels in either case, so the two versions can be compared directly.

    INPUTS:
    slope (ndarray[float]): 2D array of slopes
    mask_good (ndarray[bool]): True where a pixel is good (not bad, not in the edge margin)
    slope_unit (str): unit of the slopes, for labels
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to
    show_masked (bool): if True, the bad pixels and edge margin are masked (shown in red);
        if False, every pixel is shown

    OUTPUTS:
    None (saves a plot)
    '''

    good = mask_good & np.isfinite(slope)
    vmin, vmax = ZScaleInterval().get_limits(slope[good])

    cmap = plt.get_cmap('gray').copy()
    cmap.set_bad(color='red')  # masked (or non-finite) pixels

    if show_masked:
        img = np.ma.masked_where(~good, slope)
        mask_text = f'masked in red: bad pixels and {edge_margin}-pix edge margin'
    else:
        img = np.ma.masked_invalid(slope)
        mask_text = 'nothing masked (color scale from good pixels only)'

    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(img, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    draw_tile_borders(ax)
    ax.set_xlim(-0.5, n_pix_det - 0.5)
    ax.set_ylim(-0.5, n_pix_det - 0.5)
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title(f'{title_plot}\nSlope up the ramp (ZScale of good pixels); {mask_text}\n'
                 f'good pixels: median = {np.median(slope[good]):.3f}, '
                 f'MAD sigma = {1.4826 * np.median(np.abs(slope[good] - np.median(slope[good]))):.3f} '
                 f'{slope_unit}')
    cax = make_axes_locatable(ax).append_axes('right', size='3%', pad=0.15)
    fig.colorbar(im, cax=cax, label=f'Slope ({slope_unit})')
    plt.tight_layout()

    # high dpi so individual pixels are visible
    plt.savefig(file_name_write, dpi=200)
    plt.close()


def plot_median_vs_read(x, median_good, mean_good, median_per_tile, xlabel, title_plot, file_name_write):
    '''
    Plot the median and mean of the good pixels of the whole array as a function of readout
    (top), and the median of the good pixels of each tile (bottom)

    INPUTS:
    x (ndarray[float]): read number or time of each read
    median_good (ndarray[float]): median of the good pixels of the whole array in each read
    mean_good (ndarray[float]): mean of the good pixels of the whole array in each read
    median_per_tile (dict[str, ndarray[float]]): tile name -> median of its good pixels in each read
    xlabel (str): x-axis label
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to

    OUTPUTS:
    None (saves a plot)
    '''

    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    axs[0].plot(x, median_good, marker='o', markersize=3, label='Median of good pixels')
    axs[0].plot(x, mean_good, marker='x', markersize=3, linestyle='--', label='Mean of good pixels')
    axs[0].set_ylabel('ADU')
    axs[0].set_title(title_plot, fontsize=9)
    axs[0].legend()

    colors = plt.get_cmap('tab20')
    for i_tile, (name, med) in enumerate(median_per_tile.items()):
        axs[1].plot(x, med, marker='o', markersize=3, color=colors(i_tile % 20), label=name)
    axs[1].set_xlabel(xlabel)
    axs[1].set_ylabel('ADU')
    axs[1].set_title('Median of the good pixels of each tile', fontsize=9)
    axs[1].legend(ncol=4, fontsize=8)

    for ax in axs:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(file_name_write)
    plt.close()


def main():
    '''
    Find the reads of each tile, fuse them into full-detector reads, find the bad pixels
    (from fused read 2 - read 1), mask them and the edge margin, plot the median of the good
    pixels as a function of readout, map the slope of every pixel over the first n_reads_slope
    reads (masked), and map the slopes over the first N reads for each N in
    n_reads_slope_series (unmasked)

    INPUTS:
    None

    OUTPUTS:
    None (saves plots)
    '''

    os.makedirs(dir_write, exist_ok=True)

    # --- find the reads of each tile ---
    print('Finding the reads of each tile:')
    tile_reads = {name: find_tile_reads(subdir) for name, (subdir, *_) in tiles.items()}

    # use the number of reads that every tile has
    n_reads_per_tile = {name: len(f) for name, f in tile_reads.items()}
    n_reads = min(n_reads_per_tile.values())
    if len(set(n_reads_per_tile.values())) > 1:
        print(f'  Warning: tiles have different numbers of reads ({n_reads_per_tile}); using the first {n_reads}')
    if n_reads < 2:
        print('  Fewer than 2 reads in some tile; cannot make read 2 - read 1, so stopping')
        return
    print(f'Fusing {n_reads} reads of {len(tiles)} tiles')

    warned = set()  # tiles already warned about a shape mismatch

    # --- bad pixel mask, from the CDS of the first two fused reads ---
    cds = make_fused_read(tile_reads, 1, warned) - make_fused_read(tile_reads, 0, warned)

    mask_edge = edge_mask(cds.shape, edge_margin)
    frac_bad, mask_bad, sigma_mad = find_bad_pixels(cds, n_sigma=n_sigma_bad, mask_ignore=mask_edge)
    mask_good = ~mask_bad & ~mask_edge & np.isfinite(cds)

    plot_cds_and_mask(cds, mask_bad, mask_edge, title_plot=f'{tag} ({n_reads} reads per tile)',
                      file_name_write=os.path.join(dir_write, f'cds_read2-read1_and_mask_{tag}.png'))

    # x-axis of the ramp: read number, or time if the time between reads is known
    if t_frame is None:
        x = np.arange(n_reads, dtype=float)
        xlabel, slope_unit = 'Read number (position in sorted sequence)', 'ADU/read'
    else:
        x = t_frame * np.arange(n_reads, dtype=float)
        xlabel, slope_unit = 'Time since first read (s)', 'ADU/s'

    # reads that go into the masked slope fit: the first n_reads_slope of the ramp
    n_slope = n_reads if n_reads_slope is None else min(n_reads_slope, n_reads)
    if n_reads_slope is not None and n_reads_slope > n_reads:
        print(f'  Requested a slope fit to {n_reads_slope} reads, but there are only {n_reads}; using all of them')

    # numbers of reads for the unmasked slope maps; skip any that the ramps are too short for
    n_series = sorted(set(n for n in n_reads_slope_series if 2 <= n <= n_reads))
    n_series_skipped = sorted(set(n_reads_slope_series) - set(n_series))
    if len(n_series_skipped) > 0:
        print(f'  Skipping unmasked slope maps for N = {n_series_skipped} (need 2 <= N <= {n_reads})')

    # the running sums only need to go as far as the largest number of reads that is fit
    n_accum = max([n_slope] + n_series)

    # --- loop over the fused reads, one at a time to save memory ---
    # for each read: median and mean of the good pixels, for the whole array and each tile
    # for every pixel, over the first n_accum reads: running sums for the least-squares slope.
    # The sums after N reads give the slope over the first N reads, so each slope map is made
    # as soon as the sums reach its N.
    median_good = np.full(n_reads, np.nan)
    mean_good = np.full(n_reads, np.nan)
    median_per_tile = {name: np.full(n_reads, np.nan) for name in tiles}
    sum_x, sum_xx = 0., 0.
    sum_y = np.zeros(cds.shape)
    sum_xy = np.zeros(cds.shape)
    for i in range(n_reads):
        frame = make_fused_read(tile_reads, i, warned)

        vals = frame[mask_good & np.isfinite(frame)]
        median_good[i] = np.median(vals)
        mean_good[i] = np.mean(vals)
        for name in tiles:
            sl_y, sl_x = tile_footprint(name)
            vals_tile = frame[sl_y, sl_x][mask_good[sl_y, sl_x] & np.isfinite(frame[sl_y, sl_x])]
            if vals_tile.size > 0:
                median_per_tile[name][i] = np.median(vals_tile)

        n_used = i + 1
        if n_used > n_accum:
            continue
        sum_x += x[i]
        sum_xx += x[i] ** 2
        sum_y += frame
        sum_xy += x[i] * frame

        if n_used < 2:
            continue
        slope_now = slope_from_sums(n_used, sum_x, sum_xx, sum_y, sum_xy)

        # unmasked slope map over the first n_used reads
        if n_used in n_series:
            plot_slopes(slope_now, mask_good, slope_unit=slope_unit, show_masked=False,
                        title_plot=f'{tag}: line fit to the first {n_used} reads',
                        file_name_write=os.path.join(dir_write, f'slopes_first{n_used}reads_unmasked_{tag}.png'))
            print(f'  slope of good pixels (first {n_used} reads): '
                  f'median {np.median(slope_now[mask_good & np.isfinite(slope_now)]):.3f} {slope_unit}')

        # masked slope map over the first n_slope reads
        if n_used == n_slope:
            plot_slopes(slope_now, mask_good, slope_unit=slope_unit, show_masked=True,
                        title_plot=f'{tag}: line fit to the first {n_used} reads',
                        file_name_write=os.path.join(dir_write, f'slopes_first{n_used}reads_{tag}.png'))

    plot_median_vs_read(x, median_good, mean_good, median_per_tile, xlabel=xlabel,
                        title_plot=f'{tag}: {n_reads} reads per tile, {np.sum(mask_good)} good pix '
                                   f'({np.sum(mask_bad)} bad from read 2 - read 1, '
                                   f'{edge_margin}-pix edge margin masked)',
                        file_name_write=os.path.join(dir_write, f'median_vs_read_{tag}.png'))

    print(f'Median of good pixels: first read {median_good[0]:.1f}, last read {median_good[-1]:.1f} ADU')


if __name__ == '__main__':
    main()
