'''
Small helpers shared by the charzn_*.py characterization modules
'''

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# where all charzn_* plots go, whether run from the parent script or from a module directly
DEFAULT_OUT_DIR = (Path(__file__).resolve().parents[1] / 'scripts' / 'mct_charzn'
                   / 'output_20261209_fuller_charzn')


def robust_std(x):
    '''
    Robust standard deviation: 1.4826 * MAD, which equals sigma for Gaussian noise and is
    insensitive to bad pixels. Non-finite values are ignored.
    '''
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def save_or_show(fig, out_dir, file_name, show=False):
    '''
    Save a figure to out_dir/file_name (creating out_dir if needed); also show it if show=True.
    Closes the figure afterwards.
    '''
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, file_name)
    fig.savefig(path, dpi=200)
    print(f'  wrote {path}')
    if show:
        plt.show()
    plt.close(fig)
    return path
