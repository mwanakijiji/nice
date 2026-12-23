'''
Display of up-the-ramp reads from the MCT detector. Makes two plots:

  1.) median and mean over all pixels of a single ramp as a function of read
      (ported from read_ramp_frames() in 20261028_initial_ramps.py, as used for the 60 K ramp)
  2.) median of the good pixels of each window (tile) as a function of read, for a set of window
      ramps that tile the detector
      (ported from the bottom panel of plot_median_vs_read() in 20261125_16_tiles_mct_response.py)

For 2.), the good pixels are found as in 20261125_16_tiles_mct_response.py: read 2 - read 1 of
all the windows is placed in a 2048x2048 frame; pixels that are negative, or beyond
+-n_sigma * (1.4826 * MAD) of the median over the whole frame, are bad; a margin of edge_margin
pixels around the edges of the detector is also masked.

Standalone: run() does not depend on any other charzn_* module having run first.
'''

import glob
import os

import numpy as np
import matplotlib.pyplot as plt

from bad_pix import find_reads, read_frame
from charzn_utils import save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DIR_TROUBLESHOOTING = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
                       'nice/mct_detector/troubleshooting/')

# 1.) single ramp: 60 K up-the-ramp sequence (20261028_initial_ramps.py)
DIR_RAMP = os.path.join(DIR_TROUBLESHOOTING, 'baseline_frames_detector_good_cable/UpTheRamp/20261023153056')
FILE_LIST = find_reads(DIR_RAMP)
TITLE_RAMP = '60 K'
TAG_RAMP = '060K'
N_SAMPLE = None      # number of reads to use from the start of the ramp (None = all)
TRIM = False         # remove the 1-pix strip around the edge?

# 2.) window ramps: 16 tiles of 512x512 pix, taken 2026-11-25 (20261125_16_tiles_mct_response.py).
# The directory of each tile is searched for by name (recursively) under DIR_TILES_PARENT.
DIR_TILES_PARENT = DIR_TROUBLESHOOTING
TAG_TILES = '20261125_16_tiles'
# TILES[name] = (subdir, x_start, x_stop, y_start, y_stop); inclusive, 0-indexed detector coordinates
TILES = {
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
N_PIX_DET = 2048     # size of the full detector array (pix)
EDGE_MARGIN = 5      # width (pix) of the masked margin around the edges of the detector
N_SIGMA_BAD = 5      # outlier threshold for bad pixels

# time between reads (s); if None, the x-axis is the read number
T_FRAME = None

# marker size of the data points, the same in both plots
MARKERSIZE = 3


# ---------------------------------------------------------------------------------------------
# 1.) single ramp
# ---------------------------------------------------------------------------------------------

def median_mean_per_read(file_list, trim=False):
    '''
    Median and mean over all pixels of each read, reading one frame at a time

    INPUTS:
    file_list (list[str]): sorted read files
    trim (bool): remove the 1-pix strip around the edge

    OUTPUTS:
    median_per_read, mean_per_read (ndarray[float]): one value per read
    shape (tuple[int, int, int]): (n_reads, ny, nx) of the reads used
    '''
    median_per_read = np.full(len(file_list), np.nan)
    mean_per_read = np.full(len(file_list), np.nan)
    frame = None
    for i, file_name in enumerate(file_list):
        frame = read_frame(file_name)
        if trim:
            frame = frame[1:-1, 1:-1]
        median_per_read[i] = np.median(frame)
        mean_per_read[i] = np.mean(frame)
    shape = (len(file_list),) + (frame.shape if frame is not None else (0, 0))
    return median_per_read, mean_per_read, shape


def plot_ramp(x, median_per_read, mean_per_read, xlabel, title_plot, out_dir, file_name, show=False):
    '''
    Plot the median and mean of a ramp as a function of read (layout of 20261028_initial_ramps.py)
    '''
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, median_per_read, label='Median', marker='o', markersize=MARKERSIZE)
    ax.plot(x, mean_per_read, label='Mean', marker='x', markersize=MARKERSIZE)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Value (ADU or DN)')
    ax.set_title(title_plot, fontsize=9)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save_or_show(fig, out_dir, file_name, show=show)


# ---------------------------------------------------------------------------------------------
# 2.) window ramps
# ---------------------------------------------------------------------------------------------

def find_tile_reads(subdir, dir_parent):
    '''
    Find the directory with a given name under dir_parent, and the sorted reads within it
    '''
    matches = [d for d in glob.glob(os.path.join(dir_parent, '**', subdir), recursive=True)
               if os.path.isdir(d)]
    if len(matches) == 0:
        raise FileNotFoundError(f'No directory named {subdir} found under {dir_parent}')
    if len(matches) > 1:
        print(f'  Warning: {len(matches)} directories named {subdir}; using {matches[0]}')
    file_list = find_reads(matches[0])
    print(f'  {subdir}: {len(file_list)} reads in {matches[0]}')
    return file_list


def tile_footprint(tile):
    '''
    Row and column slices of a tile in the full detector array
    '''
    _, x_start, x_stop, y_start, y_stop = tile
    return slice(y_start, y_stop + 1), slice(x_start, x_stop + 1)


def read_tile_frame(file_name, tile, name, warned, n_pix_det=N_PIX_DET):
    '''
    Read one read of a tile, and return it with its slices in the full detector array.
    A full-detector frame is cut down to the tile's footprint; a window whose shape differs from
    the footprint is placed from the lower-left corner, overlapping part only.

    INPUTS:
    file_name (str): read file
    tile (tuple): (subdir, x_start, x_stop, y_start, y_stop)
    name (str): tile name, for warnings
    warned (set[str]): tiles already warned about a shape mismatch; updated in place

    OUTPUTS:
    frame (ndarray[float]), sl_y (slice), sl_x (slice)
    '''
    frame = read_frame(file_name)
    sl_y, sl_x = tile_footprint(tile)
    expected_shape = (sl_y.stop - sl_y.start, sl_x.stop - sl_x.start)

    if frame.shape == (n_pix_det, n_pix_det):
        frame = frame[sl_y, sl_x]
    elif frame.shape != expected_shape:
        if name not in warned:
            print(f'  Warning: tile {name} has shape {frame.shape}, but its footprint is '
                  f'{expected_shape}; using the overlapping part only')
            warned.add(name)
        ny = min(frame.shape[0], expected_shape[0])
        nx = min(frame.shape[1], expected_shape[1])
        sl_y = slice(sl_y.start, sl_y.start + ny)
        sl_x = slice(sl_x.start, sl_x.start + nx)
        frame = frame[:ny, :nx]

    return frame, sl_y, sl_x


def good_pixel_mask(tile_reads, tiles, warned, n_sigma=N_SIGMA_BAD, edge_margin=EDGE_MARGIN,
                    n_pix_det=N_PIX_DET):
    '''
    Good-pixel mask of the full detector, from read 2 - read 1 of all the tiles (as in
    find_bad_pixels() and edge_mask() of 20261125_16_tiles_mct_response.py)

    OUTPUTS:
    mask_good (ndarray[bool]): True where a pixel is covered by a tile, not bad, and not in the
        edge margin
    '''
    cds = np.full((n_pix_det, n_pix_det), np.nan)
    for name, file_list in tile_reads.items():
        read1, sl_y, sl_x = read_tile_frame(file_list[0], tiles[name], name, warned)
        read2, _, _ = read_tile_frame(file_list[1], tiles[name], name, warned)
        cds[sl_y, sl_x] = read2 - read1

    mask_edge = np.ones(cds.shape, dtype=bool)
    if edge_margin > 0:
        mask_edge[edge_margin:-edge_margin, edge_margin:-edge_margin] = False
    else:
        mask_edge[:] = False

    use = ~mask_edge & np.isfinite(cds)
    med = np.median(cds[use])
    sigma = 1.4826 * np.median(np.abs(cds[use] - med))
    mask_bad = ((cds < 0) | (np.abs(cds - med) > n_sigma * sigma)) & use

    print(f'  read 2 - read 1: median = {med:.2f}, robust sigma = {sigma:.2f}; '
          f'bad: {np.sum(mask_bad)} of {np.sum(use)} pix ({100. * np.sum(mask_bad) / np.sum(use):.3f}%)')

    return use & ~mask_bad


def plot_median_per_tile(x, median_per_tile, xlabel, title_plot, out_dir, file_name, show=False):
    '''
    Median of the good pixels of each tile vs. read (layout of the bottom panel of
    plot_median_vs_read() in 20261125_16_tiles_mct_response.py)
    '''
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = plt.get_cmap('tab20')
    for i_tile, (name, med) in enumerate(median_per_tile.items()):
        ax.plot(x, med, marker='o', markersize=MARKERSIZE, color=colors(i_tile % 20), label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('ADU')
    ax.set_title(title_plot, fontsize=9)
    ax.legend(ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_or_show(fig, out_dir, file_name, show=show)


# ---------------------------------------------------------------------------------------------

def x_axis(n_reads, t_frame):
    '''
    x values and label: read number, or time since the first read if t_frame is given
    '''
    if t_frame is None:
        return np.arange(n_reads, dtype=float), 'Read number (position in sorted sequence)'
    return t_frame * np.arange(n_reads, dtype=float), 'Time since first read (s)'


def run(out_dir, show=False, file_list=FILE_LIST, title_ramp=TITLE_RAMP, tag_ramp=TAG_RAMP,
        n_sample=N_SAMPLE, trim=TRIM, tiles=TILES, dir_tiles_parent=DIR_TILES_PARENT,
        tag_tiles=TAG_TILES, t_frame=T_FRAME, plot_ramp_single=True, plot_tiles=True):
    '''
    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plots
    file_list (list[str]): sorted reads of the single ramp, for plot 1.)
    title_ramp, tag_ramp (str): title and file-name tag of plot 1.)
    n_sample (int or None): number of reads of the single ramp to use (None = all)
    trim (bool): remove the 1-pix strip around the edge of the single ramp
    tiles (dict): tile definitions for plot 2.), as TILES
    dir_tiles_parent (str): directory under which the tile directories are searched for
    tag_tiles (str): file-name tag of plot 2.)
    t_frame (float or None): time between reads (s); None = x-axis is read number
    plot_ramp_single, plot_tiles (bool): make plot 1.) / plot 2.)

    OUTPUTS:
    (dict): 'ramp': {'median', 'mean', 'shape'}, 'tiles': {'median_per_tile', 'n_good'}
    '''
    print('\n=== Ramp display ===')
    out = {}

    # --- 1.) single ramp ---
    if plot_ramp_single:
        files = file_list if n_sample is None else file_list[:n_sample]
        dir_ramp = os.path.dirname(files[0]) if len(files) > 0 else '(none)'
        print(f'Single ramp: {len(files)} reads in {dir_ramp}')
        if len(files) == 0:
            print('  No reads found; skipping the single-ramp plot')
        else:
            median_per_read, mean_per_read, shape = median_mean_per_read(files, trim=trim)
            x, xlabel = x_axis(len(files), t_frame)
            plot_ramp(x, median_per_read, mean_per_read, xlabel=xlabel,
                      title_plot=f'{title_ramp}\n{os.path.basename(dir_ramp)}, shape={shape}, trim={trim}',
                      out_dir=out_dir, file_name=f'ramp_median_mean_vs_read_{tag_ramp}.png', show=show)
            out['ramp'] = {'median': median_per_read, 'mean': mean_per_read, 'shape': shape}

    # --- 2.) window ramps ---
    if plot_tiles:
        print('Window ramps: finding the reads of each tile')
        tile_reads = {name: find_tile_reads(t[0], dir_tiles_parent) for name, t in tiles.items()}

        # use the number of reads that every tile has
        n_reads_per_tile = {name: len(f) for name, f in tile_reads.items()}
        n_reads = min(n_reads_per_tile.values())
        if len(set(n_reads_per_tile.values())) > 1:
            print(f'  Warning: tiles have different numbers of reads ({n_reads_per_tile}); '
                  f'using the first {n_reads}')

        if n_reads < 2:
            print('  Fewer than 2 reads in some tile; cannot make read 2 - read 1, so skipping the tile plot')
        else:
            warned = set()
            mask_good = good_pixel_mask(tile_reads, tiles, warned)

            median_per_tile = {name: np.full(n_reads, np.nan) for name in tiles}
            for name, files_tile in tile_reads.items():
                for i in range(n_reads):
                    frame, sl_y, sl_x = read_tile_frame(files_tile[i], tiles[name], name, warned)
                    vals = frame[mask_good[sl_y, sl_x] & np.isfinite(frame)]
                    if vals.size > 0:
                        median_per_tile[name][i] = np.median(vals)

            x, xlabel = x_axis(n_reads, t_frame)
            plot_median_per_tile(x, median_per_tile, xlabel=xlabel,
                                 title_plot=f'{tag_tiles}: median of the good pixels of each tile '
                                            f'({n_reads} reads per tile, {np.sum(mask_good)} good pix, '
                                            f'{EDGE_MARGIN}-pix edge margin masked)',
                                 out_dir=out_dir, file_name=f'ramp_median_vs_read_per_tile_{tag_tiles}.png',
                                 show=show)
            out['tiles'] = {'median_per_tile': median_per_tile, 'n_good': int(np.sum(mask_good))}

    return out


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
