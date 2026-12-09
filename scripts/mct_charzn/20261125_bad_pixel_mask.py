# Makes a bad pixel mask of the full 2048x2048 MCT detector from the 50-read up-the-ramp full-frame
# sequence taken 2026-11-25 (20261125071904 in log_20261125.txt), using the difference of the first
# two reads (read 2 - read 1). A pixel is bad if
#   1.) it is negative in read 2 - read 1, or
#   2.) it is more than +-n_sigma_bad * sigma from the median of its block, where read 2 - read 1 is
#       split into blocks of block_size x block_size pixels and sigma = 1.4826 * MAD of the block.
#       (The illumination is uneven, so each block gets its own median and sigma.)
#   3.) it is not finite in read 2 - read 1
# The mask is saved as a FITS file (uint8, since FITS has no boolean images): 1 = bad, 0 = good.
#
# Temps during acquisition (log_20261125.txt): H2RG 88 K, Inner Sanctum 89 K, ASIC 118 K, Rad shield 189 K

import glob
import os
import re

from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt

# directory of the full-frame reads (searched recursively)
data_dir = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
            'nice/mct_detector/troubleshooting/20261125_full_frames/')

# glob pattern of the read files, and regex to get (ramp, group, read) from a file name
read_file_pattern = 'H2RG*_R*_M*_N*.fits'
read_file_regex = r'_R(\d+)_M(\d+)_N(\d+)\.fits$'

# number of reads expected in the sequence (only checked; just the first two are used)
n_reads_expected = 50

# side length (pix) of the square blocks that read 2 - read 1 is split into
block_size = 128

# outlier threshold for bad pixels, in units of each block's sigma (1.4826 * MAD)
n_sigma_bad = 7

# directory and file names to write to
dir_write = './output_20261125_bad_pixel_mask/'
file_name_mask = 'bad_pixel_mask_20261125.fits'
file_name_plot = 'bad_pixel_mask_20261125.png'


def ramp_group_read(file_name):
    '''
    Get the (ramp, group, read) numbers from a file name, so that files sort numerically

    INPUTS:
    file_name (str): e.g. 'H2RG_R01_M02_N12.fits'

    OUTPUTS:
    (tuple[int, int, int]): e.g. (1, 2, 12)
    '''
    return tuple(int(x) for x in re.search(read_file_regex, file_name).groups())


def find_reads(input_dir):
    '''
    Find the reads in a directory (recursively), sorted by (ramp, group, read)

    INPUTS:
    input_dir (str): directory to search

    OUTPUTS:
    file_list (list[str]): sorted read file names
    '''
    file_list = glob.glob(os.path.join(input_dir, '**', read_file_pattern), recursive=True)
    file_list = [f for f in file_list if re.search(read_file_regex, f)]

    # all the reads should be from one sequence, i.e. in one directory
    dirs = sorted(set(os.path.dirname(f) for f in file_list))
    if len(dirs) > 1:
        raise ValueError(f'Reads found in more than one directory under {input_dir}: {dirs}')

    return sorted(file_list, key=ramp_group_read)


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


def find_block_outliers(img, block_size, n_sigma):
    '''
    Split an image into square blocks, and flag pixels more than +-n_sigma*sigma from the
    median of their block, where sigma = 1.4826 * MAD of the block. If the image size is
    not a multiple of block_size, the blocks along the top and right edges are smaller.

    INPUTS:
    img (ndarray[float]): 2D image
    block_size (int): side length (pix) of the blocks
    n_sigma (float): outlier threshold in units of sigma

    OUTPUTS:
    mask (ndarray[bool]): True where a pixel is an outlier in its block
    n_blocks_zero_sigma (int): number of blocks whose sigma is 0 (in these, every pixel not
        equal to the median is flagged)
    '''

    mask = np.zeros(img.shape, dtype=bool)
    n_blocks_zero_sigma = 0

    for y0 in range(0, img.shape[0], block_size):
        for x0 in range(0, img.shape[1], block_size):
            block = img[y0:y0 + block_size, x0:x0 + block_size]
            finite = np.isfinite(block)
            if not np.any(finite):
                continue

            med = np.median(block[finite])
            # 1.4826 * MAD = sigma for Gaussian noise
            sigma = 1.4826 * np.median(np.abs(block[finite] - med))
            if sigma == 0:
                n_blocks_zero_sigma += 1

            mask[y0:y0 + block_size, x0:x0 + block_size] = finite & (np.abs(block - med) > n_sigma * sigma)

    return mask, n_blocks_zero_sigma


def plot_mask(mask, title_plot, file_name_write):
    '''
    Map of the bad pixel mask (bad = red, good = light gray)

    INPUTS:
    mask (ndarray[bool]): True where a pixel is bad
    title_plot (str): title of the plot
    file_name_write (str): file to write the plot to

    OUTPUTS:
    None (saves a plot)
    '''

    rgb = np.full(mask.shape + (3,), 0.8)
    rgb[mask] = [1., 0., 0.]

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(rgb, origin='lower', interpolation='nearest')
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title(title_plot)
    plt.tight_layout()

    # high dpi so individual bad pixels are visible
    plt.savefig(file_name_write, dpi=200)
    plt.close()


def main():
    '''
    Make the bad pixel mask from read 2 - read 1 and save it as a FITS file

    INPUTS:
    None

    OUTPUTS:
    None (saves a FITS file and a plot)
    '''

    os.makedirs(dir_write, exist_ok=True)

    # --- read 2 - read 1 ---
    file_list = find_reads(data_dir)
    print(f'{len(file_list)} reads found in {data_dir}')
    if len(file_list) != n_reads_expected:
        print(f'  Warning: expected {n_reads_expected} reads')
    if len(file_list) < 2:
        raise ValueError('Fewer than 2 reads; cannot make read 2 - read 1')
    print(f'  read 1: {file_list[0]}\n  read 2: {file_list[1]}')

    cds = read_frame(file_list[1]) - read_frame(file_list[0])
    n_pix = cds.size

    # --- bad pixels ---
    mask_nonfinite = ~np.isfinite(cds)
    mask_negative = cds < 0  # False where cds is NaN
    mask_outlier, n_blocks_zero_sigma = find_block_outliers(cds, block_size=block_size, n_sigma=n_sigma_bad)
    mask_bad = mask_nonfinite | mask_negative | mask_outlier

    n_blocks = int(np.ceil(cds.shape[0] / block_size) * np.ceil(cds.shape[1] / block_size))
    print(f'Read 2 - read 1: shape {cds.shape}, median {np.nanmedian(cds):.2f} ADU')
    print(f'  non-finite: {np.sum(mask_nonfinite)} pix')
    print(f'  negative: {np.sum(mask_negative)} pix ({100. * np.sum(mask_negative) / n_pix:.3f}%)')
    print(f'  beyond +-{n_sigma_bad} sigma of their {block_size}x{block_size}-pix block '
          f'({n_blocks} blocks): {np.sum(mask_outlier)} pix ({100. * np.sum(mask_outlier) / n_pix:.3f}%)')
    if n_blocks_zero_sigma > 0:
        print(f'  Warning: {n_blocks_zero_sigma} blocks have sigma = 0')
    print(f'  bad (union): {np.sum(mask_bad)} of {n_pix} pix ({100. * np.sum(mask_bad) / n_pix:.3f}%)')

    # --- save as FITS; FITS has no boolean images, so 1 = bad, 0 = good ---
    hdu = fits.PrimaryHDU(mask_bad.astype(np.uint8))
    hdr = hdu.header
    hdr['BUNIT'] = ('', '1 = bad pixel, 0 = good pixel')
    hdr['SRCREAD1'] = (os.path.basename(file_list[0]), 'first read of read 2 - read 1')
    hdr['SRCREAD2'] = (os.path.basename(file_list[1]), 'second read of read 2 - read 1')
    hdr['SRCDIR'] = (os.path.basename(os.path.normpath(os.path.dirname(file_list[0]))), 'directory of the reads')
    hdr['BLKSIZE'] = (block_size, 'side (pix) of blocks for median and MAD')
    hdr['NSIGMA'] = (n_sigma_bad, 'outlier threshold, units of 1.4826*MAD of block')
    hdr['NBADNEG'] = (int(np.sum(mask_negative)), 'pixels negative in read 2 - read 1')
    hdr['NBADOUT'] = (int(np.sum(mask_outlier)), 'pixels beyond NSIGMA of their block')
    hdr['NBADNAN'] = (int(np.sum(mask_nonfinite)), 'pixels non-finite in read 2 - read 1')
    hdr['NBAD'] = (int(np.sum(mask_bad)), 'bad pixels in total (union)')
    hdr['COMMENT'] = 'Bad pixels: negative, or beyond +-NSIGMA*1.4826*MAD of the median of their'
    hdr['COMMENT'] = 'BLKSIZE x BLKSIZE block, in read 2 - read 1; or non-finite.'

    file_name_write = os.path.join(dir_write, file_name_mask)
    hdu.writeto(file_name_write, overwrite=True)
    print(f'Saved {file_name_write}')

    plot_mask(mask_bad,
              title_plot=f'Bad pixels (red): negative in read 2 - read 1, or beyond +-{n_sigma_bad} sigma '
                         f'of their {block_size}x{block_size}-pix block\n'
                         f'{np.sum(mask_bad)} of {n_pix} pix ({100. * np.sum(mask_bad) / n_pix:.3f}%)',
              file_name_write=os.path.join(dir_write, file_name_plot))
    print(f'Saved {os.path.join(dir_write, file_name_plot)}')


if __name__ == '__main__':
    main()
