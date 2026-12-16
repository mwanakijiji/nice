'''
Read noise from one CDS frame (2 reads, preamp gain 8)

Convention as in 20261110_cds_tiles_tesselation.py: 'read noise' = noise of one CDS frame (ADU);
the noise of a single read is that / sqrt(2) (assuming the two reads are uncorrelated).

Standalone: run() builds its own bad pixel mask and best region for estimate 3.).
'''

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from astropy.stats import sigma_clipped_stats

from bad_pix import find_reads, read_frame, make_bad_pixel_mask_from_dir
from best_region import find_best_region
from charzn_utils import robust_std, save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DIR_READ_NOISE = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data/'
                  '20261202_fuller_characterization/CDSReference/20261202092129/')
FILE_LIST = find_reads(DIR_READ_NOISE)

BLOCK_SIZE = 2048          # for the bad pixel mask
REGION_SIZE = (200, 200)   # (y, x) pix, for the best region
N_REF = 4                  # H2RG reference pixels: 4 rows/cols on each edge
CH_WIDTH = 64              # columns per output channel (32 outputs)

# --- inputs for run_multi(): back-to-back exposures of 2026-12-02 ---
DATA_ROOT_MULTI = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data/'
                   '20261202_fuller_characterization')
DIR_CDS_MULTI = os.path.join(DATA_ROOT_MULTI, 'CDSReference', '20261202094233')
# number of reads N in the exposure -> directory
DIRS_RAMP = {1: os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202094328'),
             2: os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202094452'),
             4: os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202094553'),
             8: os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202094642'),
             16: os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202094740')}
N_FIT_LIST = [2, 4, 8]     # numbers of reads to fit ramps to
SAT_MEDIAN = 20000.        # ADU; a comparison is dropped if any frame in it has an active-area median above this
FRAME_TIME = 1.47528       # s between reads (FRMTIME in the headers)

# --- inputs for run_ramp_blocks(): full-frame ramps taken after the 2026-11-25 electrical fix
# (only full frames have reference pixels; windowed frames don't) ---
DIR_MCT = '/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector'
RAMPS_BLOCKS = [
    # (label, directory)
    ('20261125071904, 50 reads, ~89 K', os.path.join(DIR_MCT, 'troubleshooting', '20261125071904')),
    ('20261202093647, 20 reads, ~89 K', os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202093647')),
    ('20261202100309, 20 reads, ~89 K', os.path.join(DATA_ROOT_MULTI, 'UpTheRamp', '20261202100309')),
    ('20261210141828, 10 reads, ~89 K', os.path.join(DIR_MCT, 'data', '20261210_dark_current', '20261210141828')),
    ('20261211064551, 10 reads, ~100 K', os.path.join(DIR_MCT, 'data', '20261210_dark_current', '20261211064551')),
    ('20261211114443, 10 reads, ~105 K', os.path.join(DIR_MCT, 'data', '20261210_dark_current', '20261211114443')),
    ('20261214115931, 10 reads, ~115 K', os.path.join(DIR_MCT, 'data', '20261210_dark_current', '20261214115931')),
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
    ref_pixel_residuals(): one group per output channel in the bottom and top rows, and one
    per strip for the left and right columns

    INPUTS:
    shape (tuple[int, int]): frame shape
    n_ref, ch_width: as in ref_pixel_residuals()

    OUTPUTS:
    (list[ndarray[int]]): flat indices of each group
    '''
    idx = np.arange(shape[0] * shape[1]).reshape(shape)
    groups = []
    for strip in [idx[:n_ref, n_ref:-n_ref], idx[-n_ref:, n_ref:-n_ref]]:       # bottom, top rows
        for c0 in range(0, strip.shape[1], ch_width):
            groups.append(strip[:, c0:c0 + ch_width].ravel())
    for strip in [idx[n_ref:-n_ref, :n_ref], idx[n_ref:-n_ref, -n_ref:]]:       # left, right cols
        groups.append(strip.ravel())
    return groups


def read_file(data_dir, i_read):
    '''
    Path of read number i_read (1-based) of ramp 1 in data_dir
    '''
    return os.path.join(data_dir, f'H2RG_R01_M01_N{i_read:02d}.fits')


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


def noise_of_diff(a, b, n_ref, ch_width):
    '''
    Noise of (a - b) / sqrt(2), i.e. of one of the two (equally noisy) frames

    INPUTS:
    a, b (ndarray): frames to compare
    n_ref, ch_width: as in ref_pixel_residuals()

    OUTPUTS:
    (sigma_ref, sigma_active) (float, float): robust sigma (1.4826*MAD) of the reference pixels
        (medians subtracted per strip/channel) and of the active area (all pixels, bad ones
        included), in the units of a and b
    '''
    d = (a - b) / np.sqrt(2)
    sigma_ref = robust_std(ref_pixel_residuals(d, n_ref=n_ref, ch_width=ch_width))
    sigma_active = robust_std(d[n_ref:-n_ref, n_ref:-n_ref])
    return sigma_ref, sigma_active


def run_multi(out_dir, show=False, dir_cds=DIR_CDS_MULTI, dirs_ramp=DIRS_RAMP, n_fit_list=N_FIT_LIST,
              sat_median=SAT_MEDIAN, n_ref=N_REF, ch_width=CH_WIDTH):
    '''
    Read noise vs. the number of reads n that a ramp is fit to, from differences between
    separate exposures (which removes the fixed pattern: bias, dark, illumination).

      n = 1: read 1 of the CDS exposure minus read 1 of each ramp exposure, / sqrt(2)
      n = 2, 4, 8: least-squares slope (ADU per read) over reads 1..n of each exposure with
        N >= n reads; slope of the N = n exposure minus slope of each exposure with N > n, / sqrt(2)

    A comparison is dropped if any frame in it (either exposure) has an active-area median
    above sat_median (saturation).

    Each value is given separately for the reference pixels (no photo-signal: closest to pure
    read noise) and for the active area (also contains photon noise and reset noise).

    Expected trends, with sigma_1 = noise of one read (median of the n = 1 values):
      dashed, sigma_1 / sqrt(n): averaging n reads with independent noise gives sigma_1/sqrt(n)
        (Fowler-like sampling). It is also the trend at large n of the noise of the signal
        accumulated over the fitted ramp, slope noise x (n - 1) reads -> sqrt(12/n) sigma_1.
      dotted, sigma_1 * sqrt(12 / (n (n^2 - 1))): the exact noise of a least-squares slope over n
        reads with independent noise sigma_1 each. It falls faster than 1/sqrt(n), because more
        reads also lengthen the lever arm (sum of (t - tbar)^2 grows as n^3). At n = 2 it is
        sqrt(2) sigma_1, since the slope is then read 2 - read 1.
      The measured slope values should follow the dotted curve where read noise dominates.

    INPUTS:
    out_dir (str): directory to write the plot to
    show (bool): also show the plot
    dir_cds (str): directory of the CDS exposure
    dirs_ramp (dict[int, str]): number of reads N -> directory of that exposure
    n_fit_list (list[int]): numbers of reads to fit ramps to
    sat_median (float): saturation threshold on the active-area median of each frame (ADU)
    n_ref, ch_width: as in run()

    OUTPUTS:
    (list[dict]): one per comparison: 'n', 'label', 'sigma_ref', 'sigma_active' (ADU for n = 1,
        ADU per read for slopes; nan if dropped), 'dropped' (bool), 'max_median' (ADU)
    '''
    print('\n=== Read noise vs. number of reads fitted ===')

    cache = {}

    def get(path):
        if path not in cache:
            cache[path] = read_frame(path)
        return cache[path]

    def active_median(path):
        return float(np.median(get(path)[n_ref:-n_ref, n_ref:-n_ref]))

    rows = []

    def add(n, label, frame_a, frame_b, paths):
        max_med = max(active_median(p) for p in paths)
        dropped = max_med > sat_median
        if dropped:
            s_ref, s_act = np.nan, np.nan
        else:
            s_ref, s_act = noise_of_diff(frame_a, frame_b, n_ref=n_ref, ch_width=ch_width)
        rows.append({'n': n, 'label': label, 'sigma_ref': s_ref, 'sigma_active': s_act,
                     'dropped': dropped, 'max_median': max_med})

    # --- n = 1: raw read 1, CDS exposure vs. each ramp exposure ---
    p_cds = read_file(dir_cds, 1)
    for n_reads, d in sorted(dirs_ramp.items()):
        p = read_file(d, 1)
        add(1, f'CDS vs N={n_reads}', get(p_cds), get(p), [p_cds, p])

    # --- n = 2, 4, 8: slopes over reads 1..n ---
    for n in n_fit_list:
        if n not in dirs_ramp:
            print(f'  no exposure with N = {n} reads; skipping n = {n}')
            continue
        paths_ref = [read_file(dirs_ramp[n], i) for i in range(1, n + 1)]
        slope_ref = None
        for n_reads, d in sorted(dirs_ramp.items()):
            if n_reads <= n:
                continue
            paths = [read_file(d, i) for i in range(1, n + 1)]
            if slope_ref is None:
                slope_ref = ramp_slope([get(p) for p in paths_ref])
            add(n, f'N={n} vs N={n_reads}', slope_ref, ramp_slope([get(p) for p in paths]),
                paths_ref + paths)

    # --- table ---
    print(f'{"n fit":>5s}  {"comparison":18s} {"sigma ref":>10s} {"sigma active":>13s} '
          f'{"max median":>11s}   (units: ADU for n = 1, ADU/read for slopes)')
    for r in rows:
        note = f'  DROPPED (median > {sat_median:.0f} ADU)' if r['dropped'] else ''
        print(f'{r["n"]:5d}  {r["label"]:18s} {r["sigma_ref"]:10.2f} {r["sigma_active"]:13.2f} '
              f'{r["max_median"]:11.0f}{note}')

    # --- plot ---
    fig, ax = plt.subplots(figsize=(11, 7))
    n_grid = np.logspace(0, np.log10(max([1] + list(n_fit_list)) * 1.3), 200)
    n_grid_slope = n_grid[n_grid >= 2]
    for key, name, color, dx in [('sigma_ref', 'reference pixels', 'tab:blue', 0.97),
                                  ('sigma_active', 'active area', 'tab:orange', 1.03)]:
        kept = [r for r in rows if not r['dropped']]
        sigma_1 = np.median([r[key] for r in kept if r['n'] == 1])
        ax.plot([r['n'] * dx for r in kept], [r[key] for r in kept], 'o', color=color,
                label=f'{name} (sigma_1 = {sigma_1:.2f} ADU)')
        for r in kept:
            if r['n'] > 1:
                ax.annotate(r['label'], (r['n'] * dx, r[key]), textcoords='offset points',
                            xytext=(6 if dx > 1 else -6, 0), ha='left' if dx > 1 else 'right',
                            va='center', fontsize=7, color=color)
        ax.plot(n_grid, sigma_1 / np.sqrt(n_grid), '--', color=color, linewidth=1,
                label=f'{name}: sigma_1/sqrt(n)')
        ax.plot(n_grid_slope, sigma_1 * np.sqrt(12. / (n_grid_slope * (n_grid_slope ** 2 - 1))), ':',
                color=color, linewidth=1.5, label=f'{name}: sigma_1*sqrt(12/(n(n^2-1)))')
    dropped = [r['label'] for r in rows if r['dropped']]
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([1] + list(n_fit_list))
    ax.set_xticklabels([str(v) for v in [1] + list(n_fit_list)])
    ax.set_xlabel('n = number of reads fitted (n = 1: single raw read)')
    ax.set_ylabel('noise of one exposure (ADU for n = 1; ADU per read for slopes)')
    ax.set_title('Read noise from differences between exposures, / sqrt(2)  '
                 f'(reads {FRAME_TIME:.3f} s apart, preamp gain 8)\n'
                 'dashed: averaging n independent reads; '
                 'dotted: least-squares slope over n reads (lever arm grows with n)\n'
                 + (f'dropped (a frame with median > {sat_median:.0f} ADU): {", ".join(dropped)}'
                    if dropped else 'no comparisons dropped for saturation'),
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_or_show(fig, out_dir, 'read_noise_vs_n_reads.png', show=show)

    return rows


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
    n_ref, ch_width: as in run()

    OUTPUTS:
    (list[dict]): one per (ramp, n): 'label', 'n', 'n_pairs', 'sigma_mad', 'sigma_clip' (medians
        over pairs; ADU for n = 1, ADU per read otherwise), 'sigma_clip_all' (list, per pair)
    '''
    print('\n=== Read noise vs. number of reads fitted, reference pixels, blocks within one ramp ===')
    rows = []
    for label, d in ramps:
        files = find_reads(d)
        n_reads = len(files)
        # keep only the reference pixels of each read (as a 1D vector), to save memory
        first = read_frame(files[0])
        groups = ref_index_groups(first.shape, n_ref=n_ref, ch_width=ch_width)
        idx_all = np.concatenate(groups)
        bounds = np.cumsum([0] + [len(g) for g in groups])
        refs = [first.ravel()[idx_all]] + [read_frame(f).ravel()[idx_all] for f in files[1:]]

        def resid(v):
            return np.concatenate([v[b0:b1] - np.median(v[b0:b1]) for b0, b1 in zip(bounds[:-1], bounds[1:])])

        for n in n_block_list:
            n_blocks = n_reads // n
            if n_blocks < 2:
                continue
            blocks = [refs[i * n:(i + 1) * n] for i in range(n_blocks)]
            vals = [b[0] if n == 1 else ramp_slope(b) for b in blocks]
            s_mad, s_clip = [], []
            for a, b in zip(vals[:-1], vals[1:]):
                r = resid((b - a) / np.sqrt(2))
                s_mad.append(robust_std(r))
                s_clip.append(sigma_clipped_stats(r, sigma=5)[2])
            rows.append({'label': label, 'n': n, 'n_pairs': len(s_clip),
                         'sigma_mad': float(np.median(s_mad)), 'sigma_clip': float(np.median(s_clip)),
                         'sigma_clip_all': s_clip})

    # --- table ---
    print(f'{"ramp":36s} {"n":>3s} {"pairs":>5s} {"1.4826*MAD":>11s} {"clipped std":>12s} '
          f'{"min-max clipped":>17s}   (ADU for n = 1, ADU/read for n >= 2)')
    for r in rows:
        print(f'{r["label"]:36s} {r["n"]:3d} {r["n_pairs"]:5d} {r["sigma_mad"]:11.2f} {r["sigma_clip"]:12.2f} '
              f'{min(r["sigma_clip_all"]):8.2f}-{max(r["sigma_clip_all"]):<8.2f}')

    # --- plot (slopes only, n >= 2) ---
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = plt.cm.tab10(np.arange(len(ramps)) % 10)
    n_max = max(r['n'] for r in rows)
    n_grid_slope = np.logspace(np.log10(2), np.log10(n_max * 1.2), 200)
    for (label, _), color in zip(ramps, colors):
        rr = [r for r in rows if r['label'] == label]
        if not rr:
            continue
        # n >= 2: least-squares slopes (ADU per read), connected
        rs = [r for r in rr if r['n'] >= 2]
        if rs:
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
    ax.plot([], [], 'k:', linewidth=1.2, label='Expected least-squares slope') # sigma_2*sqrt(6/(n(n^2-1)))
    ax.set_xscale('log')
    ax.set_yscale('log')
    n_ticks = [v for v in [2, 3, 4, 5, 6, 8, 10, 15, 20, 25] if v <= n_max]
    ax.set_xticks(n_ticks)
    ax.set_xticklabels([str(v) for v in n_ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Number of reads per fit (in same ramp)')
    ax.set_ylabel('Read noise (ADU per readout)')
    # plain decimals instead of powers of 10 on the log axis (major and minor ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.yaxis.set_minor_formatter(FormatStrFormatter('%.1f'))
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
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.07, top=0.85, wspace=0.15)
    return save_or_show(fig, out_dir, 'read_noise_regions.png', show=show)


def run(out_dir, show=False, file_list=FILE_LIST, block_size=BLOCK_SIZE, region_size=REGION_SIZE,
        n_ref=N_REF, ch_width=CH_WIDTH):
    '''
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
    for label, x in [('reference pixels', ref_resid),
                     ('active pix, adjacent diffs', adj_diff),
                     (f'best region {region["size"]}, adjacent diffs, good pix', reg_diff)]:
        _, _, std_clip = sigma_clipped_stats(x, sigma=5)
        sig = robust_std(x)
        results[label] = (sig, std_clip, x)
        print(f'{label:45s} N = {x.size:8d}:  CDS noise = {sig:7.2f} ADU (1.4826*MAD), '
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
                 'dotted: Gaussians with sigma = 1.4826*MAD; adjacent diffs divided by sqrt(2)')
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_or_show(fig, out_dir, 'read_noise.png', show=show)

    plot_regions(cds, mask, region, n_ref=n_ref, ch_width=ch_width, seq_name=seq_name,
                 out_dir=out_dir, show=show)

    out = {label: (sig, std_clip) for label, (sig, std_clip, _) in results.items()}
    out['region'] = region
    return out


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
    run_multi(out_dir=DEFAULT_OUT_DIR)
    run_ramp_blocks(out_dir=DEFAULT_OUT_DIR)
