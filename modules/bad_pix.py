# Bad pixel mask functions for the MCT detector, based on scripts/mct_charzn/20261125_bad_pixel_mask.py.
#
# The mask is made from the difference of the first two reads of an up-the-ramp sequence
# (read 2 - read 1). A pixel is bad if
#   1.) it is negative in read 2 - read 1, or
#   2.) it is more than +-n_sigma * sigma from the median of its block, where read 2 - read 1 is
#       split into blocks of block_size x block_size pixels and sigma = 1.4826 * MAD of the block.
#       (The illumination is uneven, so each block gets its own median and sigma.)
#   3.) it is not finite in read 2 - read 1
#
# Reference pixels (the outer n_ref rows/cols of a full 2048x2048 H2RG frame) have no photo-signal,
# so the tests above don't apply to them: they are never flagged, and are left out of the block
# medians and MADs and of the pixel counts. By default n_ref = 4 for full 2048x2048 frames and
# 0 otherwise (windowed frames have no reference pixels).
#
# Usage as a module, e.g.:
#   import sys; sys.path.insert(0, '/path/to/nice/modules')
#   from bad_pix import make_bad_pixel_mask_from_dir
#   mask, info = make_bad_pixel_mask_from_dir(data_dir, block_size=64)
#
# Usage from the command line:
#   python bad_pix.py DATA_DIR --block_size 64 --n_sigma 7 --dir_write ./out/

import argparse
import glob
import os
import re

from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt

# glob pattern of the read files, and regex to get (ramp, group, read) from a file name
READ_FILE_PATTERN = 'H2RG*_R*_M*_N*.fits'
READ_FILE_REGEX = r'_R(\d+)_M(\d+)_N(\d+)\.fits$'

# defaults
BLOCK_SIZE_DEFAULT = 128
N_SIGMA_DEFAULT = 7
N_PIX_FULL = 2048          # side (pix) of a full H2RG frame
N_REF_DEFAULT = 4          # reference pixel rows/cols on each edge of a full frame


def ramp_group_read(file_name, read_file_regex=READ_FILE_REGEX):
    '''
    Get the (ramp, group, read) numbers from a file name, so that files sort numerically

    INPUTS:
    file_name (str): e.g. 'H2RG_R01_M02_N12.fits'
    read_file_regex (str): regex with three groups (ramp, group, read)

    OUTPUTS:
    (tuple[int, int, int]): e.g. (1, 2, 12)
    '''
    return tuple(int(x) for x in re.search(read_file_regex, file_name).groups())


def find_reads(input_dir, read_file_pattern=READ_FILE_PATTERN, read_file_regex=READ_FILE_REGEX):
    '''
    Find the reads in a directory (recursively), sorted by (ramp, group, read)

    INPUTS:
    input_dir (str): directory to search
    read_file_pattern (str): glob pattern of the read files
    read_file_regex (str): regex with three groups (ramp, group, read)

    OUTPUTS:
    file_list (list[str]): sorted read file names
    '''
    file_list = glob.glob(os.path.join(input_dir, '**', read_file_pattern), recursive=True)
    file_list = [f for f in file_list if re.search(read_file_regex, f)]

    # all the reads should be from one sequence, i.e. in one directory
    dirs = sorted(set(os.path.dirname(f) for f in file_list))
    if len(dirs) > 1:
        raise ValueError(f'Reads found in more than one directory under {input_dir}: {dirs}')

    return sorted(file_list, key=lambda f: ramp_group_read(f, read_file_regex))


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


def reference_pixel_mask(shape, n_ref):
    '''
    Mask of the reference pixels: the outer n_ref rows and columns on each edge

    INPUTS:
    shape (tuple[int, int]): frame shape
    n_ref (int): reference pixel rows/cols on each edge (0: none)

    OUTPUTS:
    mask_ref (ndarray[bool]): True on reference pixels
    '''
    mask_ref = np.zeros(shape, dtype=bool)
    if n_ref > 0:
        mask_ref[:n_ref, :] = True
        mask_ref[-n_ref:, :] = True
        mask_ref[:, :n_ref] = True
        mask_ref[:, -n_ref:] = True
    return mask_ref


def find_block_outliers(img, block_size=BLOCK_SIZE_DEFAULT, n_sigma=N_SIGMA_DEFAULT, valid=None):
    '''
    Split an image into square blocks, and flag pixels more than +-n_sigma*sigma from the
    median of their block, where sigma = 1.4826 * MAD of the block. If the image size is
    not a multiple of block_size, the blocks along the top and right edges are smaller.

    INPUTS:
    img (ndarray[float]): 2D image
    block_size (int): side length (pix) of the blocks
    n_sigma (float): outlier threshold in units of sigma
    valid (ndarray[bool] or None): only these pixels enter the median and MAD, and only these
        can be flagged (e.g. to leave out reference pixels); None: all pixels

    OUTPUTS:
    mask (ndarray[bool]): True where a pixel is an outlier in its block
    n_blocks_zero_sigma (int): number of blocks whose sigma is 0 (in these, every pixel not
        equal to the median is flagged)
    '''

    block_size = int(block_size)
    if block_size < 1:
        raise ValueError(f'block_size must be >= 1; got {block_size}')
    if valid is None:
        valid = np.ones(img.shape, dtype=bool)

    mask = np.zeros(img.shape, dtype=bool)
    n_blocks_zero_sigma = 0

    for y0 in range(0, img.shape[0], block_size):
        for x0 in range(0, img.shape[1], block_size):
            block = img[y0:y0 + block_size, x0:x0 + block_size]
            use = np.isfinite(block) & valid[y0:y0 + block_size, x0:x0 + block_size]
            if not np.any(use):
                continue

            med = np.median(block[use])
            # 1.4826 * MAD = sigma for Gaussian noise
            sigma = 1.4826 * np.median(np.abs(block[use] - med))
            if sigma == 0:
                n_blocks_zero_sigma += 1

            with np.errstate(invalid='ignore'):
                mask[y0:y0 + block_size, x0:x0 + block_size] = use & (np.abs(block - med) > n_sigma * sigma)

    return mask, n_blocks_zero_sigma


def make_bad_pixel_mask(cds, block_size=BLOCK_SIZE_DEFAULT, n_sigma=N_SIGMA_DEFAULT, n_ref=None,
                        verbose=True):
    '''
    Make a bad pixel mask from a CDS frame (read 2 - read 1)

    INPUTS:
    cds (ndarray[float]): 2D difference frame, read 2 - read 1
    block_size (int): side length (pix) of the square blocks for the median and MAD
    n_sigma (float): outlier threshold in units of each block's sigma (1.4826 * MAD)
    n_ref (int or None): reference pixel rows/cols on each edge, which are never flagged and are
        left out of the statistics and counts; None: N_REF_DEFAULT for a full
        N_PIX_FULL x N_PIX_FULL frame, 0 otherwise
    verbose (bool): print a summary

    OUTPUTS:
    mask_bad (ndarray[bool]): True where a pixel is bad (always False on reference pixels)
    info (dict): the component masks ('nonfinite', 'negative', 'outlier', 'ref') and counts;
        'n_pix' is the number of active (non-reference) pixels
    '''

    cds = np.asarray(cds, dtype=np.float64)
    if n_ref is None:
        n_ref = N_REF_DEFAULT if cds.shape == (N_PIX_FULL, N_PIX_FULL) else 0
    mask_ref = reference_pixel_mask(cds.shape, n_ref)
    active = ~mask_ref
    n_pix = int(np.sum(active))

    mask_nonfinite = ~np.isfinite(cds) & active
    with np.errstate(invalid='ignore'):
        mask_negative = (cds < 0) & active  # False where cds is NaN
    mask_outlier, n_blocks_zero_sigma = find_block_outliers(cds, block_size=block_size, n_sigma=n_sigma,
                                                            valid=active)
    mask_bad = mask_nonfinite | mask_negative | mask_outlier

    n_blocks = int(np.ceil(cds.shape[0] / block_size) * np.ceil(cds.shape[1] / block_size))

    info = {
        'block_size': int(block_size),
        'n_sigma': n_sigma,
        'n_ref': int(n_ref),
        'n_blocks': n_blocks,
        'n_blocks_zero_sigma': n_blocks_zero_sigma,
        'mask_nonfinite': mask_nonfinite,
        'mask_negative': mask_negative,
        'mask_outlier': mask_outlier,
        'mask_ref': mask_ref,
        'n_nonfinite': int(np.sum(mask_nonfinite)),
        'n_negative': int(np.sum(mask_negative)),
        'n_outlier': int(np.sum(mask_outlier)),
        'n_bad': int(np.sum(mask_bad)),
        'n_ref_pix': int(np.sum(mask_ref)),
        'n_pix': n_pix,
    }

    if verbose:
        print(f'Read 2 - read 1: shape {cds.shape}, median {np.nanmedian(cds[active]):.2f} ADU (active pixels)')
        if n_ref > 0:
            print(f'  reference pixels ({n_ref} rows/cols on each edge): {info["n_ref_pix"]} pix, '
                  f'left out; percentages below are of the {n_pix} active pix')
        print(f'  non-finite: {info["n_nonfinite"]} pix')
        print(f'  negative: {info["n_negative"]} pix ({100. * info["n_negative"] / n_pix:.3f}%)')
        print(f'  beyond +-{n_sigma} sigma of their {block_size}x{block_size}-pix block '
              f'({n_blocks} blocks): {info["n_outlier"]} pix ({100. * info["n_outlier"] / n_pix:.3f}%)')
        if n_blocks_zero_sigma > 0:
            print(f'  Warning: {n_blocks_zero_sigma} blocks have sigma = 0')
        print(f'  bad (union): {info["n_bad"]} of {n_pix} pix ({100. * info["n_bad"] / n_pix:.3f}%)')

    return mask_bad, info


def make_bad_pixel_mask_from_files(file_read1, file_read2, block_size=BLOCK_SIZE_DEFAULT,
                                   n_sigma=N_SIGMA_DEFAULT, n_ref=None, verbose=True):
    '''
    Make a bad pixel mask from two read files (read 2 - read 1)

    INPUTS:
    file_read1 (str): FITS file of read 1
    file_read2 (str): FITS file of read 2
    block_size, n_sigma, n_ref, verbose: as in make_bad_pixel_mask()

    OUTPUTS:
    mask_bad (ndarray[bool]): True where a pixel is bad
    info (dict): as in make_bad_pixel_mask(), plus 'file_read1', 'file_read2'
    '''
    if verbose:
        print(f'  read 1: {file_read1}\n  read 2: {file_read2}')

    cds = read_frame(file_read2) - read_frame(file_read1)
    mask_bad, info = make_bad_pixel_mask(cds, block_size=block_size, n_sigma=n_sigma, n_ref=n_ref,
                                         verbose=verbose)
    info['file_read1'] = file_read1
    info['file_read2'] = file_read2

    return mask_bad, info


def make_bad_pixel_mask_from_dir(data_dir, block_size=BLOCK_SIZE_DEFAULT, n_sigma=N_SIGMA_DEFAULT,
                                 n_ref=None, n_reads_expected=None, read_file_pattern=READ_FILE_PATTERN,
                                 read_file_regex=READ_FILE_REGEX, verbose=True):
    '''
    Make a bad pixel mask from the first two reads of the sequence in a directory

    INPUTS:
    data_dir (str): directory of the reads (searched recursively)
    block_size, n_sigma, n_ref, verbose: as in make_bad_pixel_mask()
    n_reads_expected (int or None): if given, warn if the number of reads found differs
    read_file_pattern, read_file_regex: as in find_reads()

    OUTPUTS:
    mask_bad (ndarray[bool]): True where a pixel is bad
    info (dict): as in make_bad_pixel_mask_from_files()
    '''
    file_list = find_reads(data_dir, read_file_pattern=read_file_pattern, read_file_regex=read_file_regex)
    if verbose:
        print(f'{len(file_list)} reads found in {data_dir}')
    if n_reads_expected is not None and len(file_list) != n_reads_expected:
        print(f'  Warning: expected {n_reads_expected} reads')
    if len(file_list) < 2:
        raise ValueError('Fewer than 2 reads; cannot make read 2 - read 1')

    return make_bad_pixel_mask_from_files(file_list[0], file_list[1], block_size=block_size,
                                          n_sigma=n_sigma, n_ref=n_ref, verbose=verbose)


def write_mask_fits(mask_bad, info, file_name_write):
    '''
    Save a bad pixel mask as FITS; FITS has no boolean images, so uint8 with 1 = bad, 0 = good

    INPUTS:
    mask_bad (ndarray[bool]): True where a pixel is bad
    info (dict): from make_bad_pixel_mask*()
    file_name_write (str): FITS file to write

    OUTPUTS:
    None (saves a FITS file)
    '''
    hdu = fits.PrimaryHDU(mask_bad.astype(np.uint8))
    hdr = hdu.header
    hdr['BUNIT'] = ('', '1 = bad pixel, 0 = good pixel')
    if 'file_read1' in info:
        hdr['SRCREAD1'] = (os.path.basename(info['file_read1']), 'first read of read 2 - read 1')
        hdr['SRCREAD2'] = (os.path.basename(info['file_read2']), 'second read of read 2 - read 1')
        hdr['SRCDIR'] = (os.path.basename(os.path.normpath(os.path.dirname(info['file_read1']))),
                         'directory of the reads')
    hdr['BLKSIZE'] = (info['block_size'], 'side (pix) of blocks for median and MAD')
    hdr['NSIGMA'] = (info['n_sigma'], 'outlier threshold, units of 1.4826*MAD of block')
    hdr['NREF'] = (info['n_ref'], 'reference pix rows/cols per edge, never flagged')
    hdr['NPIXACT'] = (info['n_pix'], 'active (non-reference) pixels')
    hdr['NBADNEG'] = (info['n_negative'], 'pixels negative in read 2 - read 1')
    hdr['NBADOUT'] = (info['n_outlier'], 'pixels beyond NSIGMA of their block')
    hdr['NBADNAN'] = (info['n_nonfinite'], 'pixels non-finite in read 2 - read 1')
    hdr['NBAD'] = (info['n_bad'], 'bad pixels in total (union)')
    hdr['COMMENT'] = 'Bad pixels: negative, or beyond +-NSIGMA*1.4826*MAD of the median of their'
    hdr['COMMENT'] = 'BLKSIZE x BLKSIZE block, in read 2 - read 1; or non-finite.'
    hdr['COMMENT'] = 'The NREF outer rows/cols (reference pixels) are left out and set to 0.'

    hdu.writeto(file_name_write, overwrite=True)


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
    Command-line entry point: make the mask from a directory of reads, save FITS and a plot
    '''
    parser = argparse.ArgumentParser(description='Make a bad pixel mask from read 2 - read 1')
    parser.add_argument('data_dir', help='directory of the reads (searched recursively)')
    parser.add_argument('--block_size', type=int, default=BLOCK_SIZE_DEFAULT,
                        help=f'side (pix) of blocks for median and MAD (default {BLOCK_SIZE_DEFAULT})')
    parser.add_argument('--n_sigma', type=float, default=N_SIGMA_DEFAULT,
                        help=f'outlier threshold in units of 1.4826*MAD (default {N_SIGMA_DEFAULT})')
    parser.add_argument('--n_ref', type=int, default=None,
                        help=f'reference pixel rows/cols per edge, left out (default: {N_REF_DEFAULT} '
                             f'for {N_PIX_FULL}x{N_PIX_FULL} frames, else 0)')
    parser.add_argument('--n_reads_expected', type=int, default=None)
    parser.add_argument('--dir_write', default='./output_bad_pixel_mask/')
    parser.add_argument('--file_name_mask', default='bad_pixel_mask.fits')
    parser.add_argument('--file_name_plot', default='bad_pixel_mask.png')
    args = parser.parse_args()

    os.makedirs(args.dir_write, exist_ok=True)

    mask_bad, info = make_bad_pixel_mask_from_dir(args.data_dir, block_size=args.block_size,
                                                  n_sigma=args.n_sigma, n_ref=args.n_ref,
                                                  n_reads_expected=args.n_reads_expected)

    file_name_fits = os.path.join(args.dir_write, args.file_name_mask)
    write_mask_fits(mask_bad, info, file_name_fits)
    print(f'Saved {file_name_fits}')

    file_name_png = os.path.join(args.dir_write, args.file_name_plot)
    plot_mask(mask_bad,
              title_plot=f'Bad pixels (red): negative in read 2 - read 1, or beyond +-{args.n_sigma} sigma '
                         f'of their {args.block_size}x{args.block_size}-pix block\n'
                         f'{info["n_bad"]} of {info["n_pix"]} active pix ({100. * info["n_bad"] / info["n_pix"]:.3f}%)'
                         + (f'; {info["n_ref"]}-pix reference border left out' if info['n_ref'] > 0 else ''),
              file_name_write=file_name_png)
    print(f'Saved {file_name_png}')


if __name__ == '__main__':
    main()
