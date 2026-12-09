'''
Read noise from one CDS frame (2 reads, preamp gain 8)

Convention as in 20261110_cds_tiles_tesselation.py: 'read noise' = noise of one CDS frame (ADU);
the noise of a single read is that / sqrt(2) (assuming the two reads are uncorrelated).

Standalone: run() builds its own bad pixel mask and best region for estimate 3.).
'''

import os

import numpy as np
import matplotlib.pyplot as plt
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
    # subtract the median of each strip (per channel, for the top/bottom rows) to remove channel offsets
    ref_parts = []
    for strip in [cds[:n_ref, n_ref:-n_ref], cds[-n_ref:, n_ref:-n_ref]]:       # bottom, top rows
        for c0 in range(0, strip.shape[1], ch_width):
            seg = strip[:, c0:c0 + ch_width]
            ref_parts.append((seg - np.median(seg)).ravel())
    for strip in [cds[n_ref:-n_ref, :n_ref], cds[n_ref:-n_ref, -n_ref:]]:       # left, right cols
        ref_parts.append((strip - np.median(strip)).ravel())
    ref_resid = np.concatenate(ref_parts)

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

    out = {label: (sig, std_clip) for label, (sig, std_clip, _) in results.items()}
    out['region'] = region
    return out


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
