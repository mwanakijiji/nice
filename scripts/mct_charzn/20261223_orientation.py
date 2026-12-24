# Reads in FITS files from the MCT detector and saves a PNG of each one, to find the orientation of
# the detector from the image of a pinhole (frames taken 2026-12-23; see log_20261223.txt)
#
# Temps during acquisition (log_20261223.txt): H2RG 91 K, Inner Sanctum 92 K,
# ASIC 116 K, Rad shield 197 K

from pathlib import Path

from astropy.io import fits
from astropy.visualization import ZScaleInterval
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

# directory of the raw data (only ever read from)
DATA_DIR = Path('/data/mct_nice_data/H2RG-C001-ASIC-SC2-B-010-JWST')

# FITS files to plot, as glob patterns relative to DATA_DIR
FILE_PATTERNS = [
    'Reference/H2RG_20261223084131_R01_M01_N01.fits',   # single frame, 1 pinhole
    'Reference/H2RG_20261219143859_R01_M01_N01.fits'    # single frame, 2 pinholes
]

# directory to write the PNGs to
OUT_DIR = Path(__file__).resolve().parent / 'output_20261223_orientation'


def find_files(data_dir: Path, patterns: list[str]) -> list[Path]:
    '''
    Find the FITS files matching any of the patterns; raises an error if a pattern matches nothing

    INPUTS:
    data_dir (Path): directory that the patterns are relative to
    patterns (list[str]): glob patterns

    OUTPUTS:
    files (list[Path]): file names, in order of the patterns and sorted within each one
    '''
    files = []
    for pattern in patterns:
        matches = sorted(data_dir.glob(pattern))
        if not matches:
            raise FileNotFoundError(f'No files match {data_dir / pattern}')
        files.extend(matches)
    return files


def read_frame(file_name: Path) -> np.ndarray:
    '''
    Read the 2D image in a FITS file, as floats (the raw reads are unsigned integers)
    '''
    return np.squeeze(fits.getdata(file_name)).astype(np.float64)


def plot_frame(frame: np.ndarray, title_plot: str, file_name_write: Path) -> None:
    '''
    Save a PNG of a frame, with a ZScale color scale. Pixel (0, 0) is at the lower left.

    INPUTS:
    frame (ndarray[float]): 2D image
    title_plot (str): title of the plot
    file_name_write (Path): file to write the plot to

    OUTPUTS:
    None (saves a plot)
    '''
    vmin, vmax = ZScaleInterval().get_limits(frame)

    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(frame, origin='lower', cmap='gray', vmin=vmin, vmax=vmax,
                   interpolation='nearest')
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title(title_plot)
    cax = make_axes_locatable(ax).append_axes('right', size='3%', pad=0.15)
    fig.colorbar(im, cax=cax, label='Counts (ADU)')
    fig.tight_layout()

    # high dpi so individual pixels are visible
    fig.savefig(file_name_write, dpi=200)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for file_name in find_files(DATA_DIR, FILE_PATTERNS):
        # reads of different sequences share file names, so keep the subdirectories in the PNG name
        relative_name = file_name.relative_to(DATA_DIR)
        file_name_write = OUT_DIR / ('_'.join(relative_name.with_suffix('').parts) + '.png')

        plot_frame(read_frame(file_name), title_plot=str(relative_name),
                   file_name_write=file_name_write)
        print(f'Saved {file_name_write}')


if __name__ == '__main__':
    main()
