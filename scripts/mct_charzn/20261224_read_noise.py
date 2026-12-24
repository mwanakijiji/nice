'''
Read noise from one CDS frame (2 reads, preamp gain 8)

Convention as in 20261110_cds_tiles_tesselation.py: 'read noise' = noise of one CDS frame (ADU);
the noise of a single read is that / sqrt(2) (assuming the two reads are uncorrelated).

Standalone: run_same_readout() builds its own bad pixel mask and best region for estimate 3.).
'''

import os
import sys
from pathlib import Path
import ipdb

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter
from astropy.stats import sigma_clipped_stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'modules'))

from bad_pix import find_reads, read_frame, make_bad_pixel_mask_from_dir
from best_region import find_best_region
from charzn_utils import robust_std, save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DIR_DATA = '/data/mct_nice_data/H2RG-C001-ASIC-SC2-B-010-JWST'
DIR_READ_NOISE = os.path.join(DIR_DATA, 'CDSReference', '20261202092129')
FILE_LIST = find_reads(DIR_READ_NOISE)

BLOCK_SIZE = 2048          # for the bad pixel mask
REGION_SIZE = (200, 200)   # (y, x) pix, for the best region
N_REF = 4                  # H2RG reference pixels: 4 rows/cols on each edge
CH_WIDTH = 64              # columns per output channel (32 outputs)
FRAME_TIME = 1.47528       # s between reads (FRMTIME in the headers)

# --- inputs for run_ramp_blocks(): full-frame ramps taken after the 2026-11-25 electrical fix
# (only full frames have reference pixels; windowed frames don't) ---
DIR_RAMPS = os.path.join(DIR_DATA, 'UpTheRamp')
RAMPS_BLOCKS = [
    # (label, directory)
    ('20261125071904, 50 reads, ~89 K', os.path.join(DIR_RAMPS, '20261125071904')),
    ('20261202093647, 20 reads, ~89 K', os.path.join(DIR_RAMPS, '20261202093647')),
    ('20261202100309, 20 reads, ~89 K', os.path.join(DIR_RAMPS, '20261202100309')),
    ('20261210141828, 10 reads, ~89 K', os.path.join(DIR_RAMPS, '20261210141828')),
    ('20261211064551, 10 reads, ~100 K', os.path.join(DIR_RAMPS, '20261211064551')),
    ('20261211114443, 10 reads, ~105 K', os.path.join(DIR_RAMPS, '20261211114443')),
    ('20261214115931, 10 reads, ~115 K', os.path.join(DIR_RAMPS, '20261214115931')),
]
N_BLOCK_LIST = list(range(1, 26))   # block sizes (reads per fit); n = 1 is the raw read; n > N_reads // 2 is skipped per ramp


def ref_pixel_residuals(frame, n_ref, ch_width):
    '''
    Reference pixel values with the median of each strip subtracted (per output channel for the
    top/bottom rows, per strip for the left/right columns), to remove channel offsets

    INPUTS:
    frame (ndarray): 2D frame (e.g. a CDS or difference frame)
    n_ref (int): reference pixel rows/cols on each edge
    ch_width (int): columns per output channel

    OUTPUTS:
    (ndarray): 1D array of residuals of all reference pixels
    '''
    flat = frame.ravel()
    return np.concatenate([flat[g] - np.median(flat[g])
                           for g in ref_index_groups(frame.shape, n_ref=n_ref, ch_width=ch_width)])


def ref_index_groups(shape, n_ref, ch_width):
    '''
    Flat indices of the reference pixels, in the groups whose medians are subtracted in
    ref_pixel_residuals(): one group per output channel in the bottom and top rows (full width,
    i.e. including the corners, so that the groups line up with the channels), and one per strip
    for the left and right columns (without the corners)

    INPUTS:
    shape (tuple[int, int]): frame shape
    n_ref, ch_width: as in ref_pixel_residuals()

    OUTPUTS:
    (list[ndarray[int]]): flat indices of each group
    '''
    if shape[1] % ch_width != 0:
        raise ValueError(f'{shape[1]} columns is not a whole number of {ch_width}-pix channels')
    idx = np.arange(shape[0] * shape[1]).reshape(shape)
    groups = []
    for strip in [idx[:n_ref, :], idx[-n_ref:, :]]:                             # bottom, top rows
        for c0 in range(0, strip.shape[1], ch_width):
            groups.append(strip[:, c0:c0 + ch_width].ravel())
    for strip in [idx[n_ref:-n_ref, :n_ref], idx[n_ref:-n_ref, -n_ref:]]:       # left, right cols
        groups.append(strip.ravel())
    return groups


def ramp_slope(frames):
    '''
    Least-squares slope, pixel by pixel, of n equally spaced reads

    INPUTS:
    frames (list[ndarray]): the n reads, in order

    OUTPUTS:
    (ndarray): slope (ADU per read interval)
    '''
    n = len(frames)
    t = np.arange(n) - (n - 1) / 2.                # read index, centered
    # with centered t, sum(t*(y - ybar)) = sum(t*y)
    num = np.zeros_like(frames[0])
    for t_i, f in zip(t, frames):
        num += t_i * f
    return num / np.sum(t ** 2)


def run_ramp_blocks(out_dir, show=False, ramps=RAMPS_BLOCKS, n_block_list=N_BLOCK_LIST,
                    n_ref=N_REF, ch_width=CH_WIDTH):
    '''
    Read noise vs. the number of reads n fit, from the reference pixels of single ramps.

    Each ramp is split into consecutive, non-overlapping blocks of n reads (left-over reads at
    the end are not used). Each block is reduced to its least-squares slope (ADU per read; for
    n = 1, the raw read), and neighboring blocks are differenced and divided by sqrt(2). The
    noise is that of the reference pixels (no photo-signal), after subtracting the median of each
    channel/strip as in ref_pixel_residuals(). All blocks of a ramp follow the same reset, so
    reset (kTC) noise cancels, also at n = 1; saturation of the active area doesn't matter.
    n runs over all integers in n_block_list up to N_reads // 2 for each ramp (at least 2 blocks
    are needed for one pair).

    Per n, the values of all neighboring-block pairs are combined by their median. Two noise
    statistics are given: 1.4826*MAD (robust, but in steps, because the data are whole ADU) and
    the 5-sigma-clipped standard deviation (plotted).

    In the plot, only the slopes (n >= 2, ADU per read) are shown. n = 1 (a single raw read, ADU)
    is a different quantity; it is still computed and printed in the table. Points are
    annotated with the number of block pairs they are the median of, wherever that number
    changes along a ramp's curve.

    Expected trend for a least-squares slope over n reads with independent noise sigma_1 per read:
    sigma_1*sqrt(12/(n(n^2-1))) (ADU per read), which is sqrt(2)*sigma_1 at n = 2. The dotted curves
    are anchored on each ramp's own n = 2 point, i.e. sigma_slope(2)*sqrt(6/(n(n^2-1))), so only
    n >= 3 tests them.

    INPUTS:
    out_dir (str): directory to write the plot to
    show (bool): also show the plot
    ramps (list[tuple[str, str]]): (label, directory) of each full-frame ramp
    n_block_list (list[int]): block sizes
    n_ref, ch_width: as in run_same_readout()

    OUTPUTS:
    (list[dict]): one per (ramp, n): 'label', 'n', 'n_pairs', 'sigma_mad', 'sigma_clip' (medians
        over pairs; ADU for n = 1, ADU per read otherwise), 'sigma_clip_all' (list, per pair)
    '''
    print('\n=== Read noise vs. number of reads fitted, reference pixels, blocks within one ramp ===')
    # one dict of results per (ramp, n)
    rows = []
    # --- noise of each ramp, for each block size n ---
    for label, d in ramps:
        # the reads of this ramp, in time order
        files = find_reads(d)
        n_reads = len(files)
        # keep only the reference pixels of each read (as a 1D vector), to save memory
        first = read_frame(files[0])
        # flat (1D) indices of the reference pixels, one array per channel (top/bottom rows) or strip
        # (left/right cols)
        groups = ref_index_groups(first.shape, n_ref=n_ref, ch_width=ch_width)
        # the same indices joined into one array, group after group
        idx_all = np.concatenate(groups)
        # start/end positions of each group in idx_all: group i is idx_all[bounds[i]:bounds[i + 1]]
        bounds = np.cumsum([0] + [len(g) for g in groups])
        # reference pixel values of each read, in the order of idx_all: one 1D array per read (the first
        # read is already in memory; the others are read in here)
        refs = [first.ravel()[idx_all]] + [read_frame(f).ravel()[idx_all] for f in files[1:]]

        # remove bias changes that occur between the blocks of frames
        # (for n>2, this is done between slopes, so it actually removes changes in the bias change RATE between the blocks) 
        # subtract from each group (channel/strip) its own median, as in ref_pixel_residuals(), but
        # for values that are already a 1D vector in the order of idx_all
        def resid(v):
            return np.concatenate([v[b0:b1] - np.median(v[b0:b1]) for b0, b1 in zip(bounds[:-1], bounds[1:])])

        # loop over the number of possible n frames to fit slopes to
        for n in n_block_list:
            # number of whole blocks of n reads in the ramp; left-over reads at the end are not used
            n_blocks = n_reads // n
            # at least 2 blocks are needed to make one difference
            if n_blocks < 2:
                continue
            # consecutive, non-overlapping blocks: block i is reads i*n to (i + 1)*n - 1
            blocks = [refs[i * n:(i + 1) * n] for i in range(n_blocks)]
            # reduce each block to one value per pixel: the read itself (n = 1) or the fitted slope
            # (n >= 2)
            vals = [b[0] if n == 1 else ramp_slope(b) for b in blocks]
            # noise of each pair of blocks, by the two statistics (see docstring)
            s_mad, s_clip = [], []
            # pairs of neighboring blocks: (0, 1), (1, 2), ...; the blocks have no reads in common, but
            # each middle block is used in two pairs, so the pairs are not fully independent
            for a, b in zip(vals[:-1], vals[1:]):
                # the difference removes what is the same in both blocks (e.g. pixel offsets for
                # n = 1, a constant slope for n >= 2); its noise is sqrt(2) x that of one block,
                # hence the division
                r = resid((b - a) / np.sqrt(2))
                s_mad.append(robust_std(r))
                # [2] is the standard deviation (the function returns mean, median, std)
                s_clip.append(sigma_clipped_stats(r, sigma=5)[2])
            # combine the pairs by their median; also keep the per-pair values, for the min-max bars
            rows.append({'label': label, 'n': n, 'n_pairs': len(s_clip),
                         'sigma_mad': float(np.median(s_mad)), 'sigma_clip': float(np.median(s_clip)),
                         'sigma_clip_all': s_clip})

    # --- table ---
    print(f'{"ramp":36s} {"n":>3s} {"pairs":>5s} {"1.4826*MAD":>11s} {"clipped std":>12s} '
          f'{"min-max clipped":>17s}   (ADU for n = 1, ADU/read for n >= 2)')
    # one line per (ramp, n); min-max is over the block pairs
    for r in rows:
        print(f'{r["label"]:36s} {r["n"]:3d} {r["n_pairs"]:5d} {r["sigma_mad"]:11.2f} {r["sigma_clip"]:12.2f} '
              f'{min(r["sigma_clip_all"]):8.2f}-{max(r["sigma_clip_all"]):<8.2f}')

    # --- plot (slopes only, n >= 2) ---
    fig, ax = plt.subplots(figsize=(11, 7))
    # one color per ramp
    colors = plt.cm.tab10(np.arange(len(ramps)) % 10)
    # largest n of any ramp; sets the extent of the expected curves and the tick marks
    n_max = max(r['n'] for r in rows)
    # finely spaced (non-integer) n, only to draw the expected curves smoothly
    n_grid_slope = np.logspace(np.log10(2), np.log10(n_max * 1.2), 200)
    for (label, _), color in zip(ramps, colors):
        # results of this ramp only; skip it if it was too short for any n
        rr = [r for r in rows if r['label'] == label]
        if not rr:
            continue
        # n >= 2: least-squares slopes (ADU per read), connected
        rs = [r for r in rr if r['n'] >= 2]
        if rs:
            # bars go from the smallest to the largest value over the block pairs (not a 1-sigma
            # error)
            ax.errorbar([r['n'] for r in rs], [r['sigma_clip'] for r in rs],
                        yerr=[[r['sigma_clip'] - min(r['sigma_clip_all']) for r in rs],
                              [max(r['sigma_clip_all']) - r['sigma_clip'] for r in rs]],
                        fmt='o-', color=color, linewidth=0.8, capsize=3, label=label)
        # expected curve for white noise, anchored on this ramp's n = 2 point
        sigma_2 = [r['sigma_clip'] for r in rr if r['n'] == 2]
        if sigma_2:
            ax.plot(n_grid_slope,
                    sigma_2[0] * np.sqrt(6. / (n_grid_slope * (n_grid_slope ** 2 - 1))),
                    ':', color=color, linewidth=1.2, alpha=0.6)
        # number of block pairs behind each point (only where it changes): small, above right
        prev = None
        for r in rs:
            if r['n_pairs'] == prev:
                continue
            prev = r['n_pairs']
            ax.annotate(str(r['n_pairs']), (r['n'], r['sigma_clip']), textcoords='offset points',
                        xytext=(4, 4), ha='left', va='bottom', fontsize=6, color=color)
    # empty curve, only to get a single legend entry for all of the dotted curves
    ax.plot([], [], 'k:', linewidth=1.2, label='Expected least-squares slope') # sigma_2*sqrt(6/(n(n^2-1)))
    # log-log axes, with x ticks labeled at chosen integers n (minor x tick labels are off)
    ax.set_xscale('log')
    ax.set_yscale('log')
    n_ticks = [v for v in [2, 3, 4, 5, 6, 8, 10, 15, 20, 25] if v <= n_max]
    ax.set_xticks(n_ticks)
    ax.set_xticklabels([str(v) for v in n_ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Number of reads per fit (in same ramp)')
    ax.set_ylabel('Read noise based on fitted slope frames (ADU per readout)')
    # plain decimals instead of powers of 10 on the log axis, with as many digits as each value
    # needs (a fixed '%.1f' printed minor ticks below 0.1 all as '0.1')
    fmt = FuncFormatter(lambda y, _: f'{y:g}')
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)
    ax.set_title('Read noise from reference pixels: neighboring blocks of n reads within one ramp, '
                 'differenced, / sqrt(2)\n'
                 'points: median over block pairs of the 5-sigma-clipped std (bars: min-max; '
                 'small numbers: number of pairs); '
                 f'reads {FRAME_TIME:.3f} s apart, preamp gain 8\n'
                 'dotted curves: expected for white noise, anchored on each ramp\'s own n = 2 point',
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_or_show(fig, out_dir, 'read_noise_ramp_blocks.png', show=show)

    return rows


def plot_regions(cds, mask, region, n_ref, ch_width, seq_name, out_dir, show=False, n_ch_zoom=3):
    '''
    FYI plot of the pixels that go into each read-noise estimate, on the CDS frame:
      left: the full frame, with
        1.) the reference pixel strips (n_ref rows/cols on each edge; cyan),
        2.) the active area (everything inside them; yellow dashed outline),
        3.) the best region (blue), whose bad pixels (red) are left out;
      middle: a blow-up of the lower-left corner, where the n_ref-pix strips and the boundaries
        between output channels (which the top/bottom reference rows are split along) are visible;
      right: a blow-up of the best region, where its bad pixels are visible.

    INPUTS:
    cds (ndarray): CDS frame
    mask (ndarray[bool]): True where a pixel is bad
    region (dict): from find_best_region()
    n_ref (int): reference pixel rows/cols on each edge
    ch_width (int): columns per output channel
    seq_name (str): name of the sequence, for the title
    out_dir (str): directory to write the plot to
    show (bool): also show the plot
    n_ch_zoom (int): the blow-up spans this many channels on a side

    OUTPUTS:
    (str): path of the plot
    '''
    ny, nx = cds.shape
    vmin, vmax = np.nanpercentile(cds, [1, 99])

    # bad pixels inside the best region, as a red overlay (transparent elsewhere)
    bad_reg = np.zeros_like(mask, dtype=bool)
    bad_reg[region['slice']] = mask[region['slice']]
    overlay_bad = np.zeros((ny, nx, 4))
    overlay_bad[bad_reg] = [1., 0., 0., 1.]
    # reference pixel strips, as a cyan overlay
    ref = np.ones((ny, nx), dtype=bool)
    ref[n_ref:-n_ref, n_ref:-n_ref] = False
    overlay_ref = np.zeros((ny, nx, 4))
    overlay_ref[ref] = [0., 1., 1., 0.8]

    fig, axes = plt.subplots(1, 3, figsize=(27, 10))
    zoom = n_ch_zoom * ch_width
    for ax, (x_lim, y_lim) in zip(axes, [((-0.5, nx - 0.5), (-0.5, ny - 0.5)),
                                         ((-0.5, zoom - 0.5), (-0.5, zoom - 0.5)),
                                         ((region['x0'] - 0.5, region['x1'] - 0.5),
                                          (region['y0'] - 0.5, region['y1'] - 0.5))]):
        ax.imshow(cds, origin='lower', cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.imshow(overlay_ref, origin='lower', interpolation='nearest')
        ax.imshow(overlay_bad, origin='lower', interpolation='nearest')
        # active area: pixel edges of the region inside the reference strips
        ax.add_patch(Rectangle((n_ref - 0.5, n_ref - 0.5), nx - 2 * n_ref, ny - 2 * n_ref,
                               fill=False, edgecolor='yellow', linestyle='dashed', linewidth=1.5))
        ax.add_patch(Rectangle((region['x0'] - 0.5, region['y0'] - 0.5),
                               region['size'][1], region['size'][0],
                               fill=False, edgecolor='blue', linewidth=2))
        # output-channel boundaries
        for c in range(ch_width, nx, ch_width):
            ax.axvline(c - 0.5, color='magenta', linewidth=0.5, alpha=0.6)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')

    n_bad_reg = int(np.sum(bad_reg))
    axes[0].set_title(f'Pixels used for the read-noise estimates, {seq_name} (CDS frame, 1-99% stretch)\n'
                      f'1.) cyan: reference pixels ({n_ref} rows/cols on each edge)\n'
                      f'2.) yellow dashed: active area [{n_ref}:{ny - n_ref}, {n_ref}:{nx - n_ref}]\n'
                      f'3.) blue: best region [y {region["y0"]}:{region["y1"]}, '
                      f'x {region["x0"]}:{region["x1"]}]; {n_bad_reg} bad pix in it (red) left out\n'
                      f'noise in 2.) and 3.) is from differences of horizontally adjacent pixels, / sqrt(2)\n'
                      f'magenta: output-channel boundaries (every {ch_width} cols)',
                      fontsize=10)
    axes[1].set_title(f'Blow-up of the lower-left corner ({zoom}x{zoom} pix)\n'
                      f'top/bottom reference rows: median subtracted per channel (magenta);\n'
                      f'left/right reference cols: median subtracted per strip',
                      fontsize=10)
    axes[2].set_title(f'Blow-up of the best region [y {region["y0"]}:{region["y1"]}, '
                      f'x {region["x0"]}:{region["x1"]}]\n'
                      f'red: {n_bad_reg} bad pix, left out of estimate 3.)',
                      fontsize=10)
    # fixed margins (tight_layout clipped the multi-line titles)
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.07, top=0.84, wspace=0.15)
    return save_or_show(fig, out_dir, 'read_noise_regions.png', show=show)


def plot_ref_pixel_mask(shape: tuple[int, int], n_ref: int, ch_width: int, out_dir: str,
                        show: bool = False, zoom: int = 32) -> str:
    '''
    FYI boolean plot of the pixels considered to be reference pixels, i.e. exactly those returned
    by ref_index_groups(): the full frame (left), and a blow-up of the lower-left corner (right)

    INPUTS:
    shape (tuple[int, int]): frame shape
    n_ref, ch_width: as in ref_index_groups()
    out_dir (str): directory to write the plot to
    show (bool): also show the plot
    zoom (int): size of the blow-up (pix on a side)

    OUTPUTS:
    (str): path of the plot
    '''
    is_ref = np.zeros(shape, dtype=bool)
    is_ref.flat[np.concatenate(ref_index_groups(shape, n_ref=n_ref, ch_width=ch_width))] = True

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    for ax in axes:
        ax.imshow(is_ref, origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')
    axes[0].set_title(f'Reference pixels (white = True): {np.sum(is_ref)} of {is_ref.size} pix')
    axes[1].set_xlim(-0.5, zoom - 0.5)
    axes[1].set_ylim(-0.5, zoom - 0.5)
    axes[1].set_title(f'Blow-up of the lower-left corner ({zoom}x{zoom} pix)')
    fig.tight_layout()
    return save_or_show(fig, out_dir, 'read_noise_ref_pixel_mask.png', show=show)


def run_same_readout(out_dir, show=False, file_list=FILE_LIST, block_size=BLOCK_SIZE,
                     region_size=REGION_SIZE, n_ref=N_REF, ch_width=CH_WIDTH):
    '''
    Read noise from the pixel-to-pixel scatter within one CDS frame

    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plot
    file_list (list[str]): the two reads of the CDS frame, sorted
    block_size (int): block size for the bad pixel mask's sigma-outlier search
    region_size (tuple[int, int]): (y, x) size of the best region
    n_ref (int): reference pixel rows/cols on each edge
    ch_width (int): columns per output channel

    OUTPUTS:
    (dict): label -> (robust CDS sigma, sigma-clipped CDS std) in ADU, plus 'region'
    '''
    print('\n=== Read noise ===')
    print(f'{len(file_list)} reads: {[os.path.basename(f) for f in file_list]}')

    # single CDS frame
    cds = read_frame(file_list[1]) - read_frame(file_list[0])

    # bad pixel mask and best region of this same CDS frame, for estimate 3.)
    mask, _ = make_bad_pixel_mask_from_dir(data_dir=os.path.dirname(file_list[0]), block_size=block_size)
    region = find_best_region(mask=mask, size=region_size)

    # --- 1.) reference pixels: no photo-signal, so this is closest to pure read noise ---
    ref_resid = ref_pixel_residuals(cds, n_ref=n_ref, ch_width=ch_width)

    # --- 2.) active pixels: differences of horizontally adjacent pixels (same channel), which removes
    # smooth illumination/dark structure; the difference of two pixels has sqrt(2) x the CDS noise.
    # This still includes shot noise of the signal and pixel-to-pixel (PRNU/dark) variation,
    # so it is an upper limit on the read noise. ---
    active = cds[n_ref:-n_ref, n_ref:-n_ref]
    adj_diff = (active[:, 0::2] - active[:, 1::2]).ravel() / np.sqrt(2)

    # --- 3.) same as 2.), but only in the best region, and only good pixels ---
    cds_reg = np.where(mask, np.nan, cds)[region['slice']]
    reg_diff = (cds_reg[:, 0::2] - cds_reg[:, 1::2]).ravel() / np.sqrt(2)
    reg_diff = reg_diff[np.isfinite(reg_diff)]

    results = {}
    for label, x in [('reference pixels, channel/strip median subtracted', ref_resid),
                     ('active pix, diffs of horizontally adjacent pix', adj_diff),
                     (f'best region {region["size"]}, diffs of horizontally adjacent good pix',
                      reg_diff)]:
        _, _, std_clip = sigma_clipped_stats(x, sigma=5)
        sig = robust_std(x)
        results[label] = (sig, std_clip, x)
        print(f'{label:62s} N = {x.size:8d}:  CDS noise = {sig:7.2f} ADU (1.4826*MAD), '
              f'{std_clip:7.2f} ADU (5-sigma-clipped std)  ->  per read = {sig / np.sqrt(2):7.2f} ADU')

    # --- plot: histograms with the Gaussian of the robust sigma ---
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(-150, 150, 301)
    for label, (sig, _, x) in results.items():
        ax.hist(x, bins=bins, density=True, histtype='step', linewidth=1.5,
                label=f'{label}: sigma_CDS = {sig:.2f} ADU')
        ax.plot(bins, np.exp(-0.5 * (bins / sig) ** 2) / (np.sqrt(2 * np.pi) * sig), 'k:', linewidth=1)
    ax.set_yscale('log')
    ax.set_ylim(1e-6, None)
    ax.set_xlabel('CDS residual (ADU)')
    ax.set_ylabel('probability density')
    seq_name = os.path.basename(os.path.dirname(file_list[0]))
    ax.set_title(f'Read noise, {seq_name} (CDS, preamp gain 8)\n'
                 'active pix and best region: differences of horizontally adjacent pixels, / sqrt(2)\n'
                 'reference pixels: values minus their channel/strip median (no differencing)\n'
                 'dotted: Gaussians with sigma = 1.4826*MAD', fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_or_show(fig, out_dir, 'read_noise.png', show=show)

    plot_regions(cds, mask, region, n_ref=n_ref, ch_width=ch_width, seq_name=seq_name,
                 out_dir=out_dir, show=show)
    plot_ref_pixel_mask(cds.shape, n_ref=n_ref, ch_width=ch_width, out_dir=out_dir, show=show)

    out = {label: (sig, std_clip) for label, (sig, std_clip, _) in results.items()}
    out['region'] = region
    return out


if __name__ == '__main__':
    run_same_readout(out_dir=DEFAULT_OUT_DIR)
    run_ramp_blocks(out_dir=DEFAULT_OUT_DIR)
