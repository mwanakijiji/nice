'''
Integration times vs. subarray size, from frames taken in 'window' mode (single frame and CDS)
plus one frame in 'full frame' mode
'''

import glob
import os

import numpy as np
import astropy.io.fits as fits
import matplotlib.pyplot as plt

from charzn_utils import save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs ---
DIR_INTEGRATION_TIMES = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data/'
                         '20261203_integration_times')

# most of the frames are taken as 'single frame', others as CDS (same integration times given the size);
# either way, they are taken in 'window' mode
FILE_LIST_SINGLE_FRAMES = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '*.fits'))
FILE_LIST_CDS_2048 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124045', '*_N01.fits'))
FILE_LIST_CDS_2000 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124412', '*_N01.fits'))
FILE_LIST_CDS_1950 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124818', '*_N01.fits'))
FILE_LIST_CDS_1900 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203125324', '*_N01.fits'))

# one frame that was taken in 'full frame' mode
FILE_LIST_FULL_FRAME = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203123904', '*_N01.fits'))

FILE_LIST_WINDOW = (FILE_LIST_SINGLE_FRAMES + FILE_LIST_CDS_2048 + FILE_LIST_CDS_2000
             + FILE_LIST_CDS_1950 + FILE_LIST_CDS_1900)


def run(out_dir, show=False, file_list=FILE_LIST_WINDOW):
    '''
    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plot
    file_list (list[str]): FITS files to read EXPTIME and shapes from

    OUTPUTS:
    (dict): 'files', 'integration_time', 'shape_edge', 'shape_tot_pix' (lists, one entry per file)
    '''
    print('\n=== Integration times ===')
    print(f'{len(file_list)} frames')

    integration_time_array = []
    shape_edge_array = []
    shape_tot_pix_array = []
    for file in file_list:
        array, header = fits.getdata(file, header=True)
        integration_time_array.append(float(header['EXPTIME']))
        shape_edge_array.append(array.shape[0])
        shape_tot_pix_array.append(array.shape[0] * array.shape[1])

    # read in the one frame taken in 'full frame' mode
    array_full_frame, header_full_frame = fits.getdata(FILE_LIST_FULL_FRAME[0], header=True)
    integration_time_full_frame_only = float(header_full_frame['EXPTIME'])
    shape_edge_full_frame_only = array_full_frame.shape[0]
    shape_tot_full_frame_only = array_full_frame.shape[0] * array_full_frame.shape[1]

    # integration time vs. edge length; total pixels on a secondary x-axis across the top.
    # The top axis is tied to the bottom one through total = edge**2, which holds for square subarrays
    if not np.array_equal(np.array(shape_tot_pix_array), np.array(shape_edge_array) ** 2):
        print('  WARNING: not all subarrays are square; the top (total pixels) axis assumes edge**2')

    fig, ax = plt.subplots(figsize=(10, 6))
    # window mode frames
    ax.scatter(shape_edge_array, integration_time_array, color='C0', label='Window mode')
    # full frame mode
    ax.axhline(y=integration_time_full_frame_only, linestyle='--', color='gray')
    ax.scatter([shape_edge_full_frame_only],[integration_time_full_frame_only], color='red', label='Full frame mode')

    ax.set_xlabel('Square subarray edge length (pix)')
    ax.set_ylabel('Int. time (s)')
    ax.set_yscale('log')
    ax.legend()
    ax_tot = ax.secondary_xaxis('top', functions=(lambda n: np.asarray(n, dtype=float) ** 2,
                                                  lambda n: np.sqrt(np.clip(n, 0, None))))
    ax_tot.set_xlabel('Subarray total pixels')
    ax.set_title('Integration times vs. subarray size')
    fig.tight_layout()
    save_or_show(fig, out_dir, 'integration_times.png', show=show)

    return {'files': list(file_list), 'integration_time': integration_time_array,
            'shape_edge': shape_edge_array, 'shape_tot_pix': shape_tot_pix_array}


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
