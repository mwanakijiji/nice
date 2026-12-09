# Reads in full-frame (2048x2048) up-the-ramp reads of the MCT detector, taken 2026-11-25, and
#   1.) identifies bad pixels from the difference of the first two reads (read 2 - read 1), using
#       the same criterion as 20261110_cds_tiles_tesselation.py (negative, or beyond +-n_sigma*sigma)
#   2.) masks the bad pixels and a margin of width edge_margin pixels around the edges of the array
#   3.) plots the median (and mean) of the remaining 'good' pixels as a function of readout
#   4.) makes maps of the read 2 - read 1 frame and of the mask (bad pixels in red, edge margin in blue)
#   5.) fits a line to the first n_reads_slope reads of every pixel, and maps the slopes with the
#       bad pixels and edge margin masked
#   6.) for each N in n_reads_slope_series, fits a line to the first N reads of every pixel, and
#       maps the slopes with nothing masked
#
# Every directory under data_dir_parent that contains reads is treated as a separate sequence.
# Reads are expected to be named like H2RG_R01_M01_N01.fits or H2RG_20261022130907_R01_M01_N01.fits,
# and are ordered by (ramp, group, read).
#
# Temps during acquisition (log_20261125.txt): H2RG 88 K, Inner Sanctum 89 K, ASIC 118 K, Rad shield 189 K

import glob
import os
import re

from astropy.io import fits
from astropy.visualization import ZScaleInterval
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import ipdb

# parent directory of the full-frame reads (searched recursively)
data_dir_parent = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
                   'nice/mct_detector/troubleshooting/20261125_full_frames/')

# glob pattern of the read files, and regex to get (ramp, group, read) from a file name
read_file_pattern = 'H2RG*_R*_M*_N*.fits'
read_file_regex = r'_R(\d+)_M(\d+)_N(\d+)\.fits$'

# directory to write plots to
dir_write = './output_20261125_full_frames/'

# width (pix) of the margin around the edges of the array that is masked
edge_margin = 5

# outlier threshold for bad pixels
n_sigma_bad = 5

# number of reads, from the start of the sequence, that the slope of each pixel is fit to for
# the masked slope map (None = all reads)
n_reads_slope = 6

# numbers of reads, from the start of the sequence, to fit slopes to for the unmasked slope maps
# (one map per value)
n_reads_slope_series = list(range(2, 7))

# time between reads (s); if None, the x-axis of the time series is the read number, and
# slopes are in ADU/read
t_frame = None


def ramp_group_read(file_name):
    '''
    Get the (ramp, group, read) numbers from a file name, so that files sort numerically

    INPUTS:
    file_name (str): e.g. 'H2RG_R01_M02_N12.fits'

    OUTPUTS:
    (tuple[int, int, int]): e.g. (1, 2, 12)
    '''
    return tuple(int(x) for x in re.search(read_file_regex, file_name).groups())


def find_sequences(parent_dir):
    '''
    Find all the reads under a parent directory, and group them by the directory they are in

    INPUTS:
    parent_dir (str): directory to search recursively

    OUTPUTS:
    sequences (dict[str, list[str]]): directory -> read file names, sorted by (ramp, group, read)
    '''

    file_list = glob.glob(os.path.join(parent_dir, '**', read_file_pattern), recursive=True)
    file_list = [f for f in file_list if re.search(read_file_regex, f)]

    sequences = {}
    for file_name in file_list:
        sequences.setdefault(os.path.dirname(file_name), []).append(file_name)
    for dir_name in sequences:
        sequences[dir_name] = sorted(sequences[dir_name], key=ramp_group_read)

    return dict(sorted(sequences.items()))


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


def plot_cds_and_mask(cds, mask_bad, mask_edge, title_plot, file_name_write):
    '''
    Side-by-side maps of the CDS frame used to find bad pixels (ZScale of the good pixels)
    and of the mask (bad pixels in red, edge margin in blue)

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

    im = axs[0].imshow(cds, origin='lower', cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
    axs[0].set_title(f'Read 2 - read 1, ZScale of good pixels\n'
                     f'median of good pixels = {np.median(cds[good]):.1f} ADU')
    cax = make_axes_locatable(axs[0]).append_axes('right', size='3%', pad=0.15)
    fig.colorbar(im, cax=cax, label='ADU')

    # RGB image: light gray = good; red = bad; blue = edge margin
    rgb = np.full(cds.shape + (3,), 0.8)
    rgb[mask_bad] = [1., 0., 0.]
    rgb[mask_edge] = [0.3, 0.3, 1.]
    axs[1].imshow(rgb, origin='lower', interpolation='nearest')
    axs[1].set_title(f'Bad pixels (red; negative, or beyond +-{n_sigma_bad} sigma in read 2 - read 1): '
                     f'{np.sum(mask_bad)} pix ({100. * np.sum(mask_bad) / np.sum(~mask_edge):.2f}% of non-edge)\n'
                     f'edge margin (blue): {edge_margin} pix wide')

    for ax in axs:
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')
    fig.suptitle(title_plot)
    plt.tight_layout()

    # high dpi so individual bad pixels are visible
    plt.savefig(file_name_write, dpi=200)
    plt.close()


def plot_slopes(slope, mask_good, slope_unit, title_plot, file_name_write, show_masked=True):
    '''
    Map of the fitted slope up the ramp of every pixel. The color scale is the ZScale of
    the good pixels in either case, so the two versions can be compared directly.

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


def plot_median_vs_read(x, median_good, mean_good, xlabel, title_plot, file_name_write):
    '''
    Plot the median and mean of the good pixels as a function of readout

    INPUTS:
    x (ndarray[float]): read number or time of each read
    median_good (ndarray[float]): median of the good pixels in each read
    mean_good (ndarray[float]): mean of the good pixels in each read
    xlabel (str): x-axis label
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to

    OUTPUTS:
    None (saves a plot)
    '''

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, median_good, marker='o', markersize=3, label='Median of good pixels')
    ax.plot(x, mean_good, marker='x', markersize=3, linestyle='--', label='Mean of good pixels')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('ADU')
    ax.set_title(title_plot, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(file_name_write)
    plt.close()


def process_sequence(dir_name, file_list):
    '''
    Find the bad pixels of one sequence of reads (from read 2 - read 1), mask them and the
    edge margin, plot the median of the good pixels as a function of readout, map the
    slope of every pixel over the first n_reads_slope reads (masked), and map the slopes
    over the first N reads for each N in n_reads_slope_series (unmasked)

    INPUTS:
    dir_name (str): directory containing the reads
    file_list (list[str]): read file names, sorted by (ramp, group, read)

    OUTPUTS:
    median_good (ndarray[float]): median of the good pixels in each read
    slope (ndarray[float]): 2D array of the fitted slope of each pixel over the first
        n_reads_slope reads
    '''

    tag = os.path.relpath(dir_name, data_dir_parent).replace(os.sep, '_')
    if tag == '.':
        tag = os.path.basename(os.path.normpath(dir_name))
    print(f'Sequence {tag}: {len(file_list)} reads')

    if len(file_list) < 2:
        print('  Fewer than 2 reads; cannot make read 2 - read 1, so skipping this sequence')
        return None, None

    # --- bad pixel mask, from the CDS of the first two reads ---
    cds = read_frame(file_list[1]) - read_frame(file_list[0])

    mask_edge = edge_mask(cds.shape, edge_margin)
    frac_bad, mask_bad, sigma_mad = find_bad_pixels(cds, n_sigma=n_sigma_bad, mask_ignore=mask_edge)
    mask_good = ~mask_bad & ~mask_edge

    plot_cds_and_mask(cds, mask_bad, mask_edge, title_plot=f'{tag} ({len(file_list)} reads)',
                      file_name_write=os.path.join(dir_write, f'cds_read2-read1_and_mask_{tag}.png'))

    # x-axis of the ramp: read number, or time if the time between reads is known
    if t_frame is None:
        x = np.arange(len(file_list), dtype=float)
        xlabel, slope_unit = 'Read number (position in sorted sequence)', 'ADU/read'
    else:
        x = t_frame * np.arange(len(file_list), dtype=float)
        xlabel, slope_unit = 'Time since first read (s)', 'ADU/s'

    # reads that go into the masked slope fit: the first n_reads_slope of the sequence
    n_slope = len(file_list) if n_reads_slope is None else min(n_reads_slope, len(file_list))
    if n_reads_slope is not None and n_reads_slope > len(file_list):
        print(f'  Requested a slope fit to {n_reads_slope} reads, but there are only {len(file_list)}; using all of them')

    # numbers of reads for the unmasked slope maps; skip any that the sequence is too short for
    n_series = sorted(set(n for n in n_reads_slope_series if 2 <= n <= len(file_list)))
    n_series_skipped = sorted(set(n_reads_slope_series) - set(n_series))
    if len(n_series_skipped) > 0:
        print(f'  Skipping unmasked slope maps for N = {n_series_skipped} (need 2 <= N <= {len(file_list)})')

    # the running sums only need to go as far as the largest number of reads that is fit
    n_accum = max([n_slope] + n_series)

    # --- loop over the reads, one at a time to save memory ---
    # for each read: median and mean of the good pixels
    # for every pixel, over the first n_accum reads: running sums for the least-squares slope.
    # The sums after N reads give the slope over the first N reads, so each slope map is made
    # as soon as the sums reach its N.
    median_good = np.full(len(file_list), np.nan)
    mean_good = np.full(len(file_list), np.nan)
    n_used, sum_x, sum_xx = 0, 0., 0.
    sum_y = np.zeros(cds.shape)
    sum_xy = np.zeros(cds.shape)
    slope = None
    for i, file_name in enumerate(file_list):
        frame = read_frame(file_name)
        if frame.shape != mask_good.shape:
            print(f'  Skipping {file_name}: shape {frame.shape} differs from {mask_good.shape}')
            continue
        vals = frame[mask_good & np.isfinite(frame)]
        median_good[i] = np.median(vals)
        mean_good[i] = np.mean(vals)

        if n_used >= n_accum:
            continue
        n_used += 1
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
            slope = slope_now
            plot_slopes(slope, mask_good, slope_unit=slope_unit, show_masked=True,
                        title_plot=f'{tag}: line fit to the first {n_used} reads',
                        file_name_write=os.path.join(dir_write, f'slopes_first{n_used}reads_{tag}.png'))

    plot_median_vs_read(x, median_good, mean_good, xlabel=xlabel,
                        title_plot=f'{tag}: {len(file_list)} reads, {np.sum(mask_good)} good pix '
                                   f'({np.sum(mask_bad)} bad from read 2 - read 1, '
                                   f'{edge_margin}-pix edge margin masked)',
                        file_name_write=os.path.join(dir_write, f'median_vs_read_{tag}.png'))

    print(f'  median of good pixels: first read {median_good[0]:.1f}, last read {median_good[-1]:.1f} ADU')

    if slope is None:
        print(f'  Only {n_used} usable reads; could not fit slopes to {n_slope} reads')

    return median_good, slope


def main():
    '''
    Process every sequence of reads under data_dir_parent

    INPUTS:
    None

    OUTPUTS:
    None (saves plots)
    '''

    os.makedirs(dir_write, exist_ok=True)

    sequences = find_sequences(data_dir_parent)
    if len(sequences) == 0:
        print(f'No files matching {read_file_pattern} found under {data_dir_parent}')
        return

    for dir_name, file_list in sequences.items():
        process_sequence(dir_name, file_list)


if __name__ == '__main__':
    main()
