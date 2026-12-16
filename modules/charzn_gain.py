'''
Gain (e-/ADU) of the MCT detector

STUB: not implemented yet. Fill in the inputs below and the body of run().

Standalone: run() should not depend on any other charzn_* module having run first.
'''

import glob
import os

import numpy as np
import astropy.io.fits as fits
import matplotlib.pyplot as plt

from bad_pix import find_reads, read_frame
from charzn_utils import robust_std, save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs (TODO) ---
DIR_GAIN = None     # TODO: directory of the frames to measure the gain from
FILE_LIST = []      # TODO: e.g. find_reads(DIR_GAIN), or explicit glob lists

'''
+++++++++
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
++++++++++
'''

def run(out_dir, show=False, file_list=FILE_LIST):
    '''
    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plots
    file_list (list[str]): FITS files to measure the gain from

    OUTPUTS:
    (dict): TODO, e.g. 'gain' (e-/ADU)
    '''
    print('\n=== Gain ===')
    print(f'{len(file_list)} files')

    # TODO: measure the gain and plot it, saving with save_or_show(fig, out_dir, 'gain.png', show=show)
    raise NotImplementedError('charzn_gain.run() is a stub')


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
