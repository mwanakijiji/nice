'''
Bad pixel comparison between a pre-COVID (2020) and a post-COVID (2026) CDS frame

Standalone: run() builds both masks and plots them side by side.
'''

import os

import numpy as np
import matplotlib.pyplot as plt

from bad_pix import make_bad_pixel_mask_from_dir
from charzn_utils import save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DATA_ROOT = '/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data'

#DIR_PRE_COVID_2014 = os.path.join(DATA_ROOT, 'pre_covid/CDSReference/20140807153127')
DIR_PRE_COVID_2020 = os.path.join(DATA_ROOT, 'pre_covid/CDSReference/20200113103739')
DIR_POST_COVID_2026 = os.path.join(DATA_ROOT, '20261202_fuller_characterization/CDSReference/20261202092129')

DIRS = [DIR_PRE_COVID_2020, DIR_POST_COVID_2026]

BLOCK_SIZE = 2048


def run(out_dir, show=False, dirs=DIRS, block_size=BLOCK_SIZE):
    '''
    Make a bad pixel mask for each directory in dirs, and plot them side by side

    Reference pixels (4-pix border of full 2048x2048 frames) are never flagged, and the
    percentages are of the active pixels (see bad_pix.make_bad_pixel_mask()).

    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plots
    dirs (list[str]): directories of CDS reads
    block_size (int): block size for the sigma-outlier search

    OUTPUTS:
    (dict): 'masks' (list[ndarray[bool]]), 'infos' (list[dict]), 'basenames' (list[str])
    '''
    print('\n=== Bad pixel comparison ===')
    masks, infos, basenames = [], [], []
    for d in dirs:
        mask, info = make_bad_pixel_mask_from_dir(data_dir=d, block_size=block_size)
        masks.append(mask)
        infos.append(info)
        basenames.append(os.path.basename(os.path.normpath(d)))

    fig, axs = plt.subplots(1, len(masks), figsize=(8 * len(masks), 8), squeeze=False)
    for ax, mask, info, title in zip(axs[0], masks, infos, basenames):
        # boolean mask: good pixels are light gray, bad pixels are red, reference pixels dark gray
        rgb = np.full(mask.shape + (3,), 0.85)
        rgb[info['mask_ref']] = [0.4, 0.4, 0.4]
        rgb[mask] = [1., 0., 0.]
        ax.imshow(rgb, origin='lower', interpolation='nearest')
        ax.set_title(f'{title}\n{info["n_bad"]} bad / {info["n_pix"]} active pix '
                     f'({100. * info["n_bad"] / info["n_pix"]:.2f}%)'
                     + (f'; dark gray: {info["n_ref"]}-pix reference border' if info['n_ref'] > 0 else ''))
        ax.set_xlabel('x (pix)')
        ax.set_ylabel('y (pix)')
    fig.suptitle('Bad pixels (some differences in settings)')
    fig.tight_layout()
    save_or_show(fig, out_dir, 'bad_pixels_comparison.png', show=show)

    return {'masks': masks, 'infos': infos, 'basenames': basenames}


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
