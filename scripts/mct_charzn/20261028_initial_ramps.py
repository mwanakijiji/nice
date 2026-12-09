# Makes some initial plots of the first data from the MCT that indicates that it is alive

import glob
import os
import re

from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
import ipdb


def ramp_group_read(file_name):
    # 'H2RG_R01_M02_N12.fits' -> (1, 2, 12), so files sort numerically by ramp, then group, then read
    return tuple(int(x) for x in re.search(r'_R(\d+)_M(\d+)_N(\d+)\.fits$', file_name).groups())


def read_ramp_frames(input_dir: str, n_sample=None, plot_title=None, plot_file_name='median_mean_vs_read.png', trim=False):
    '''
    Read in all the FITS files from a directory, sort them, and plot the median and the mean of
    the arrays as a function of readout.

    INPUTS:
    input_dir (str): absolute path of the dir containing the input FITS files
    n_sample (int or None): number of reads to load (None = all)
    plot_title (str): title
    plot_file_name (str): file name of the plot to save
    trim (bool): remove the 1-pixel strip around the edge?

    OUTPUTS:
    (None): saves a plot
    '''

    pattern = os.path.join(input_dir, 'H2RG_R*_M*_N*.fits')
    file_list = sorted(glob.glob(pattern), key=ramp_group_read)
    if n_sample is not None:
        file_list = file_list[:n_sample]

    print(f'{len(file_list)} files found in {input_dir}')

    cube = []
    for file_name in file_list:
        with fits.open(file_name) as hdul:
            cube.append(np.asarray(hdul[0].data, dtype=float))
    cube = np.array(cube)                 # shape (n_frames, ny, nx)
    # frame position in the sorted (ramp, group, read) sequence; N alone repeats across ramps/groups
    read_nums = np.arange(len(file_list))

    if trim:
        cube = cube[:,1:-1,1:-1]

    print(cube.shape)

    # median and mean for each frame (over all pixels)
    median_per_frame = np.median(cube, axis=(1,2))
    mean_per_frame = np.mean(cube, axis=(1,2))

    plt.figure(figsize=(12, 5))
    plt.plot(read_nums, median_per_frame, label='Median', marker='o')
    plt.plot(read_nums, mean_per_frame, label='Mean', marker='x')
    plt.xlabel('Read number')
    plt.ylabel('Value (ADU or DN)')
    plt.title(f'{plot_title}\n{os.path.basename(input_dir)}, shape={cube.shape}, trim={trim}', fontsize=9)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_file_name)
    plt.close()
    print(f'Saved {plot_file_name}')

    return


def dark_subt_frame(abs_path_sci: str, abs_path_dark: str):
    '''
    Read in a 'science' and dark frame, and display a plot of the dark-subtracted frame

    INPUTS:
    abs_path_sci (str): absolute path of the science frame
    abs_path_dark (str): absolute path of the dark frame

    OUTPUTS:
    (None): displays plot
    '''

    with fits.open(abs_path_sci) as hdul:
        sci = np.asarray(hdul[0].data, dtype=float)
    with fits.open(abs_path_dark) as hdul:
        dark = np.asarray(hdul[0].data, dtype=float)

    dark_subt = sci - dark

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # science and dark frames with their own percentile scaling
    for ax, img, title in zip(axs[:2], [sci, dark],
                              [f'Science\n{os.path.basename(abs_path_sci)}',
                               f'Dark\n{os.path.basename(abs_path_dark)}']):
        vmin, vmax = np.percentile(img, [1, 99])
        im = ax.imshow(img, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, label='ADU')

    # dark-subtracted frame, with a symmetric diverging scale
    lim = np.percentile(np.abs(dark_subt), 99)
    im = axs[2].imshow(dark_subt, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim)
    axs[2].set_title(f'Science − dark\nmedian = {np.median(dark_subt):.1f} ADU', fontsize=9)
    fig.colorbar(im, ax=axs[2], label='ADU')

    plt.tight_layout()
    plt.show()

    return


data_dir_130k = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable/'
             'UpTheRamp/20261022131335')
read_ramp_frames(input_dir=data_dir_130k, n_sample=None, plot_title='130 K', plot_file_name='median_mean_vs_read_130K.png')

data_dir_60k = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable/'
             'UpTheRamp/20261023153056')
read_ramp_frames(input_dir=data_dir_60k, n_sample=None, plot_title=f'60 K', plot_file_name='median_mean_vs_read_060K.png', trim=False)

data_dir_test = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable/'
             'UpTheRamp/20261023155056/')
read_ramp_frames(input_dir=data_dir_test, n_sample=None, plot_title=f'60 K', plot_file_name='median_mean_vs_read_test.png', trim=False)

# sci: H2RG_20261022130907_R01_M01_N01
# dark: H2RG_20261013140047_R01_M01_N01
data_dir = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable/'
             'Reference')
raw_sci_abs_path = os.path.join(data_dir, 'H2RG_20261022130907_R01_M01_N01.fits')
dark_abs_path = os.path.join(data_dir, 'H2RG_20261013140047_R01_M01_N01.fits')
dark_subt_frame(abs_path_sci=raw_sci_abs_path, abs_path_dark=dark_abs_path)



'''

DATA_ROOT = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable')  # directory containing UpTheRamp/, Reference/, etc.
DIR_NAME = '20261023160245'          # windowed, room-temperature up-the-ramp sequence
# DIR_NAME = '20261016125128'          # smooth incline
N_SAMPLE = 1200                       # number of reads to load (None = all)

read_ramp_frames(os.path.join(DATA_ROOT, 'UpTheRamp', DIR_NAME), n_sample=N_SAMPLE,
                 plot_file_name=f'median_mean_vs_read_{DIR_NAME}.png')

# %% [markdown]
# # Plot slopes

# %%
DATA_ROOT = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable')  # directory containing UpTheRamp/, Reference/, etc.
DIR_NAME = '20261013140403'          # windowed, room-temperature up-the-ramp sequence
TEMP = 140 # temperature of these frames
N_SAMPLE = 100                       # number of reads to load (None = all)
RAMP, GROUP = 1, 1                   # which R?? and M?? to read

dir_path = os.path.join(DATA_ROOT, 'UpTheRamp', DIR_NAME)


# %%
def read_index(file_name):
    # 'H2RG_R01_M01_N12.fits' -> 12 (sort numerically, since N100 sorts before N11 as a string)
    return int(re.search(r'_N(\d+)\.fits$', file_name).group(1))

pattern = os.path.join(dir_path, f'H2RG_R{RAMP:02d}_M{GROUP:02d}_N*.fits')
file_list = sorted(glob.glob(pattern), key=read_index)
if N_SAMPLE is not None:
    file_list = file_list[:N_SAMPLE]

print(f'{len(file_list)} files found in {dir_path}')

# %%
cube = []
for file_name in file_list:
    with fits.open(file_name) as hdul:
        cube.append(np.asarray(hdul[0].data, dtype=float))
cube = np.array(cube)                 # shape (n_reads, ny, nx)
read_nums = np.array([read_index(f) for f in file_list])

print(cube.shape)

# %%
mean_frame = np.mean(cube, axis=0)

# linear fit up the ramp for every pixel at once: polyfit takes y of shape (n_reads, n_pix)
n_reads, ny, nx = cube.shape
coeffs = np.polyfit(read_nums, cube.reshape(n_reads, ny * nx), deg=1)
slope_frame = coeffs[0].reshape(ny, nx)   # ADU / read

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, img, title, label in zip(axs, [mean_frame, slope_frame],
                                 ['Mean of all reads', 'Fitted slope up the ramp'],
                                 ['ADU', 'ADU / read']):
    vmin, vmax = np.percentile(img, [1, 99])
    im = ax.imshow(img, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=label)
fig.suptitle(f'{DIR_NAME} ({TEMP} K)')
plt.tight_layout()
plt.savefig('junk_diffs.png')

print(f'median slope = {np.median(slope_frame):.3f} ADU/read')



# %% [markdown]
# # Comparison of full array reads at different temperatures

# %%
# single frame, normal clocking, single-ended detector output, keyed by H2RG temperature (K)
single_frame_files = {
    60: 'H2RG_20261013140047_R01_M01_N01.fits',
    140: 'H2RG_20261012102748_R01_M01_N01.fits',
    293: 'H2RG_20261016092615_R01_M01_N01.fits',
}

frames_by_temp = {}
for temp, file_basename in single_frame_files.items():
    file_name = os.path.join(DATA_ROOT, 'Reference', file_basename)
    with fits.open(file_name) as hdul:
        frames_by_temp[temp] = np.asarray(hdul[0].data, dtype=float)
    print(f'{temp} K: {file_name}, shape {frames_by_temp[temp].shape}')

diffs = {temp: frames_by_temp[temp] - frames_by_temp[60] for temp in [140, 293]}

fig, axs = plt.subplots(2, 3, figsize=(18, 11))

# top row: the frames themselves
for ax, temp in zip(axs[0], [60, 140, 293]):
    img = frames_by_temp[temp]
    vmin, vmax = np.percentile(img, [1, 99])
    im = ax.imshow(img, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(f'{temp} K\n{single_frame_files[temp]}', fontsize=9)
    fig.colorbar(im, ax=ax, label='ADU')

# bottom row: differences relative to 60 K, with a symmetric diverging scale
for ax, temp in zip(axs[1], [140, 293]):
    img = diffs[temp]
    lim = np.percentile(np.abs(img), 99)
    im = ax.imshow(img, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax.set_title(f'{temp} K − 60 K\nmedian = {np.median(img):.1f} ADU', fontsize=9)
    fig.colorbar(im, ax=ax, label='ADU')
axs[1, 2].axis('off')

plt.tight_layout()
plt.savefig('junk_diff_temps.png')
'''



