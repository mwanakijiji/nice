'''
Well depth (full-well capacity) of the MCT detector

STUB: not implemented yet. Fill in the inputs below and the body of run().

Standalone: run() should not depend on any other charzn_* module having run first.
'''

import glob
import os

import numpy as np
import astropy.io.fits as fits
import matplotlib.pyplot as plt

from bad_pix import find_reads, read_frame
from charzn_utils import save_or_show, DEFAULT_OUT_DIR

# --- prepopulated inputs (TODO) ---
DIR_WELL_DEPTH = None   # TODO: directory of the frames to measure the well depth from
FILE_LIST = []          # TODO: e.g. find_reads(DIR_WELL_DEPTH), or explicit glob lists

########
DIR_INTEGRATION_TIMES = '/Users/eckhartspalding/Documents/job_science/postdoc_eth/nice/mct_detector/data/'
FILE_LIST_SINGLE_FRAMES = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '*.fits'))
FILE_LIST_CDS_2048 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124045', '*_N01.fits'))
FILE_LIST_CDS_2000 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124412', '*_N01.fits'))
FILE_LIST_CDS_1950 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203124818', '*_N01.fits'))
FILE_LIST_CDS_1900 = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203125324', '*_N01.fits'))

# one frame that was taken in 'full frame' mode
FILE_LIST_FULL_FRAME = glob.glob(os.path.join(DIR_INTEGRATION_TIMES, '20261203123904', '*_N01.fits'))

FILE_LIST_WINDOW = (FILE_LIST_SINGLE_FRAMES + FILE_LIST_CDS_2048 + FILE_LIST_CDS_2000
             + FILE_LIST_CDS_1950 + FILE_LIST_CDS_1900)
########

def run(out_dir, show=False, file_list=FILE_LIST):
    '''
    INPUTS:
    out_dir (str): directory to write plots to
    show (bool): also show the plots
    file_list (list[str]): FITS files to measure the well depth from

    OUTPUTS:
    (dict): TODO, e.g. 'well_depth' (ADU)
    '''
    print('\n=== Well depth ===')
    print(f'{len(file_list)} files')

    # TODO: measure the well depth and plot it, saving with save_or_show(fig, out_dir, 'well_depth.png', show=show)
    raise NotImplementedError('charzn_well_depth.run() is a stub')


if __name__ == '__main__':
    run(out_dir=DEFAULT_OUT_DIR)
