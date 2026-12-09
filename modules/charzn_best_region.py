'''
Best region for spectra: find the size_y x size_x region with the fewest bad pixels, then count
bad pixels in an L x W spectral footprint stepped across that region

Standalone: run() builds its own bad pixel mask.
'''

import os

import numpy as np
import matplotlib.pyplot as plt

from bad_pix import make_bad_pixel_mask_from_dir
from best_region import find_best_region, plot_best_region
from box_sum import box_sum, plot_box_sum, plot_box_sum_hist
from charzn_utils import save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DATA_ROOT = '/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data'
DIR_MASK = os.path.join(DATA_ROOT, '20261202_fuller_characterization/CDSReference/20261202092129')

BLOCK_SIZE = 2048
REGION_SIZE = (200, 200)    # (y, x) pix
L_FOOTPRINT = 150           # spectral footprint length (vertical, pix)
W_FOOTPRINT = 5             # spectral footprint width (horizontal, pix)


def run(out_dir, show=False, dir_mask=DIR_MASK, block_size=BLOCK_SIZE, region_size=REGION_SIZE,
        L=L_FOOTPRINT, W=W_FOOTPRINT):
    '''
    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plots made here (the library plots are only saved)
    dir_mask (str): directory of the CDS reads to make the bad pixel mask from
    block_size (int): block size for the sigma-outlier search
    region_size (tuple[int, int]): (y, x) size of the region to search for
    L, W (int): spectral footprint size along y and x (pix)

    OUTPUTS:
    (dict): 'mask', 'region', 'box_sums'
    '''
    print('\n=== Best region for spectra ===')
    os.makedirs(out_dir, exist_ok=True)

    mask, _ = make_bad_pixel_mask_from_dir(data_dir=dir_mask, block_size=block_size)

    region = find_best_region(mask=mask, size=region_size)
    plot_best_region(mask=mask, region=region, file_name_write=os.path.join(out_dir, 'best_region.png'))

    bad_in_region = mask[region['slice']]

    # blow-up of the region, and fraction of bad pixels per row
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    axs[0].imshow(bad_in_region, origin='lower', interpolation='nearest')
    axs[0].set_title(f'Bad pixels in best region {region["size"]}')
    axs[0].set_xlabel('x (pix, in region)')
    axs[0].set_ylabel('y (pix, in region)')
    axs[1].plot(np.sum(bad_in_region, axis=1) / bad_in_region.shape[1])
    axs[1].set_xlabel('y (pix, in region)')
    axs[1].set_ylabel('fraction of row that is bad')
    fig.tight_layout()
    save_or_show(fig, out_dir, 'best_region_rows.png', show=show)

    # how many bad pixels in a spectral footprint of L x W, within this best region?
    sums = box_sum(bad_in_region, L=L, W=W)
    plot_box_sum(bad_in_region, L=L, W=W, as_percent=True,
                 file_name_write=os.path.join(out_dir, 'box_sum.png'))
    plot_box_sum_hist(bad_in_region, L=L, W=W, file_name_write=os.path.join(out_dir, 'box_sum_hist.png'))

    return {'mask': mask, 'region': region, 'box_sums': sums}


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
