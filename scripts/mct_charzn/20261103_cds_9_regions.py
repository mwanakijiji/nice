# Makes some initial plots of the first data from the MCT that indicates that it is alive

import glob
import os
import re
import sys
from pathlib import Path

from astropy.io import fits
from astropy import units as u
from astropy.visualization import ZScaleInterval
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import ipdb

# import radiometric model fcns from radiometry_mct
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'radiometry_mct'))
from radiometry_mct import photon_rate_per_pixel, wavel_to_nu


def find_bad_pixels(cds, n_sigma=5):
    '''
    Identify bad pixels in a CDS image as the union of
      1.) pixels with negative values
      2.) pixels more than +-n_sigma*sigma from the median, where sigma is
          estimated robustly from the MAD so the bad pixels don't inflate it

    INPUTS:
    cds: 2D array, the CDS image (after subtraction)
    n_sigma: float, the outlier threshold in units of sigma

    OUTPUTS:
    frac_bad: float, fraction (0 to 1) of (finite) pixels that are bad
    mask: 2D boolean array, True where a pixel is bad
    sigma: float, robust sigma (1.4826 * MAD)
    '''

    med = np.nanmedian(cds)
    # 1.4826 * MAD = sigma for Gaussian noise
    sigma = 1.4826 * np.nanmedian(np.abs(cds - med))

    mask_negative = cds < 0
    mask_outlier = np.abs(cds - med) > n_sigma * sigma
    mask = mask_negative | mask_outlier

    n_finite = np.sum(np.isfinite(cds))
    frac_bad = np.sum(mask) / n_finite

    print(f'  robust sigma = {sigma:.2f}; negative: {np.sum(mask_negative)} pix; '
          f'beyond +-{n_sigma} sigma: {np.sum(mask_outlier)} pix; '
          f'union: {np.sum(mask)} of {n_finite} pix (fraction {frac_bad:.5f})')

    return frac_bad, mask, sigma


def annotate_red(ax, number_window, median_val):
    '''
    Write the window number and median value in large red lettering, on a white
    background, in the upper-left of the axes
    '''
    ax.text(0.03, 0.95, f'Window {number_window}\nmedian = {median_val:.1f}',
            transform=ax.transAxes, color='red', fontsize=20, fontweight='bold',
            va='top', ha='left',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, boxstyle='round,pad=0.3'))


def read_cds_frames(input_dir, title_plot, file_name_write, number_window, trim=True):
    '''
    Read in all the FITS frames in the directory (not recursively), sort them
    by filename, and subtract the second from the first. Display a plot of the
    CDS image (ZScale stretch) with the column-median profile along the top and
    the row-median profile along the right side.

    INPUTS:
    input_dir: string, the directory containing the FITS frames
    title_plot: string, the title of the plot
    file_name_write: string, the name of the file to write the plot to
    number_window: int, the window number (for annotating the plots)
    trim: boolean, whether to trim the edges of the window (which usually has a different response)

    OUTPUTS:
    np.median(cds), np.std(cds): float, the median and standard deviation of the CDS
    frac_bad: float, fraction (0 to 1) of bad pixels (see find_bad_pixels)
    sigma_mad: float, robust sigma of the CDS (1.4826 * MAD)
    '''

    file_list = sorted(glob.glob(os.path.join(input_dir, '*.fits')))

    if len(file_list) < 2:
        raise ValueError(f'Need at least 2 FITS files in {input_dir}; found {len(file_list)}')
    if len(file_list) > 2:
        print(f'Warning: found {len(file_list)} FITS files in {input_dir}; using only the first two:')
    print(f'  first:  {os.path.basename(file_list[0])}')
    print(f'  second: {os.path.basename(file_list[1])}')

    # cast to float so that unsigned-int detector data doesn't wrap around on subtraction
    frame_first = np.squeeze(fits.getdata(file_list[0])).astype(np.float64)
    frame_second = np.squeeze(fits.getdata(file_list[1])).astype(np.float64)

    if trim:
        frame_first = frame_first[1:-2, 1:-2]
        frame_second = frame_second[1:-2, 1:-2]

    cds = frame_second - frame_first
    median_cds = np.nanmedian(cds)

    frac_bad, mask_bad, sigma_mad = find_bad_pixels(cds, n_sigma=5)

    # row and column median profiles
    row_profile = np.nanmedian(cds, axis=1)  # one value per row (y)
    col_profile = np.nanmedian(cds, axis=0)  # one value per column (x)

    # --- CDS image with profiles along its axes ---

    # ZScale stretch (ignoring NaNs)
    vmin, vmax = ZScaleInterval().get_limits(cds[np.isfinite(cds)])

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cds, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
    annotate_red(ax, number_window, median_cds)
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')

    # attach the profile panels so they share the image's x- and y-axes
    divider = make_axes_locatable(ax)
    ax_col = divider.append_axes('top', size='25%', pad=0.1, sharex=ax)
    ax_row = divider.append_axes('right', size='25%', pad=0.1, sharey=ax)
    ax_cbar = divider.append_axes('bottom', size='4%', pad=0.6)

    # column profile: x along the image's x-axis
    ax_col.plot(np.arange(len(col_profile)), col_profile, color='tab:blue', linewidth=4)
    ax_col.axhline(median_cds, color='gray', linestyle='--', linewidth=0.8)
    ax_col.set_ylabel('Col. median\n(ADU)')
    ax_col.tick_params(labelbottom=False)

    # row profile: rotated so y runs along the image's y-axis
    ax_row.plot(row_profile, np.arange(len(row_profile)), color='tab:blue', linewidth=4)
    ax_row.axvline(median_cds, color='gray', linestyle='--', linewidth=0.8)
    ax_row.set_xlabel('Row median\n(ADU)')
    ax_row.tick_params(labelleft=False)

    fig.colorbar(im, cax=ax_cbar, orientation='horizontal', label='ADU (second - first)')

    ax_col.set_title(title_plot + '\n' + f'CDS: {os.path.basename(os.path.normpath(input_dir))}\n'
                     f'median = {median_cds:.1f}, std = {np.nanstd(cds):.1f}, '
                     f'MAD sigma = {sigma_mad:.1f}, bad = {100. * frac_bad:.3f}%')

    #plt.show()
    plt.savefig(file_name_write)
    plt.close()

    return np.median(cds), np.std(cds), frac_bad, sigma_mad


def make_bar_plot(array, number_array, std_array=None, file_name_write=None,
                  ylabel='Median CDS (ADU)', title='Median CDS per window',
                  bar_label_fcn=lambda val: f'{val:.1f}', frac_bad_array=None,
                  std_array_2=None, std_label='MAD sigma', std_label_2='np.std'):
    '''
    Make a bar plot of a per-window quantity, one bar per window number

    INPUTS:
    array: list of floats, the value for each window (e.g., median CDS, bad pixel fraction)
    number_array: list of ints, the window number corresponding to each value
    std_array: (optional) list of floats, plotted as error bars
    file_name_write: (optional) string, file to write the plot to; if None, the plot is displayed
    ylabel, title: strings for the plot
    bar_label_fcn: function mapping a bar's value to the string printed above it
    frac_bad_array: (optional) list of floats, fraction (0 to 1) of bad pixels in each window;
        if given, printed above each bar as a percentage rounded to the nearest integer
    std_array_2: (optional) list of floats, a second set of error bars, drawn in a different
        color and offset slightly in x from the first
    std_label, std_label_2: legend labels for the two sets of error bars (used if std_array_2 given)
    '''

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(number_array, array, color='tab:blue', edgecolor='black')

    # error bars; if there are two sets, offset them slightly in x so they don't overlap
    dx = 0.12 if std_array_2 is not None else 0.
    if std_array is not None:
        ax.errorbar(np.array(number_array) - dx, array, yerr=std_array, fmt='none',
                    ecolor='tab:orange', elinewidth=2, capsize=4, label=std_label)
    if std_array_2 is not None:
        ax.errorbar(np.array(number_array) + dx, array, yerr=std_array_2, fmt='none',
                    ecolor='black', elinewidth=2, capsize=4, label=std_label_2)
        ax.legend()

    # label each bar with its value (and bad-pixel percentage, if given)
    for i, (num, val) in enumerate(zip(number_array, array)):

        label = bar_label_fcn(val)
        if frac_bad_array is not None:
            label += f'\n{100. * frac_bad_array[i]:.0f}% bad'

        # place the label beyond the end of the larger error bar, if there is one
        err_1 = std_array[i] if std_array is not None else 0.
        err_2 = std_array_2[i] if std_array_2 is not None else 0.
        err = max(err_1, err_2)
        y_label = val + err if val >= 0 else val - err

        ax.annotate(label, xy=(num, y_label), xytext=(0, 3 if val >= 0 else -3),
                    textcoords='offset points', ha='center',
                    va='bottom' if val >= 0 else 'top', fontsize=8)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(number_array)
    ax.set_xlabel('Window number')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(y=0.15)  # headroom so the labels aren't clipped
    plt.tight_layout()

    if file_name_write is not None:
        plt.savefig(file_name_write)
        plt.close()
    else:
        plt.show()


def plot_data_vs_model(median_cds_array, sigma_mad_array, number_array,
                       gain, t_int, T_pinhole, T_hemisphere,
                       pinhole_configs=None,
                       wavel_cuton=1.0*u.um, wavel_cutoff=5.3*u.um,
                       T_hemisphere_array=np.linspace(55, 273, 100)*u.K,
                       frame_time=1.47528, saturation_counts=2**16, readout_noise_up_limit=1200,
                       file_name_write=None):
    '''
    Overplot the measured median CDS rate of each window on the radiometric model
    (counts per pixel per second vs. hemisphere temperature) from radiometry_mct.py

    INPUTS:
    median_cds_array: list of floats, median CDS of each window (ADU per integration)
    sigma_mad_array: list of floats, robust sigma of the CDS of each window (ADU); plotted as error bars
    number_array: list of ints, window numbers
    gain: float, detector gain (e/ADU), passed to the model as gain_det
    t_int: integration time (Quantity with time units, or float in sec) over which the CDS accumulated
    T_pinhole: Quantity (K), actual temperature of the pinhole
    T_hemisphere: Quantity (K), actual temperature of the hemisphere
    pinhole_configs: list of (label, width, length, distance) tuples (Quantities) for which to
        plot model curves; defaults to the three cases in radiometry_mct.main()
    wavel_cuton, wavel_cutoff: Quantities, detector wavelength cut-on and cut-off
    T_hemisphere_array: Quantity array (K), hemisphere temperatures over which to evaluate the model
    frame_time, saturation_counts, readout_noise_up_limit: for the reference lines (as in radiometry_mct.main())
    file_name_write: (optional) string, file to write the plot to; if None, the plot is displayed
    '''

    t_int = u.Quantity(t_int, u.s)
    T_pinhole = u.Quantity(T_pinhole, u.K)
    T_hemisphere = u.Quantity(T_hemisphere, u.K)

    if pinhole_configs is None:
        # same cases as in radiometry_mct.main(); the 30 um diameter pinhole is
        # approximated as a square of side (D/2)*sqrt(pi)
        pinhole_configs = [
            ('No pinhole', 0*u.um, 0*u.um, 10*u.mm),
            ('30 um pinhole', (30/2)*np.sqrt(np.pi)*u.um, (30/2)*np.sqrt(np.pi)*u.um, 10*u.mm),
            ('30x0.5 mm slit', 0.5*u.mm, 30*u.mm, 10*u.mm),
        ]

    nu_det_cuton = wavel_to_nu(wavel_cuton)
    nu_det_cutoff = wavel_to_nu(wavel_cutoff)

    fig, ax = plt.subplots(figsize=(9, 6))

    # --- model curves ---
    for label, width, length, dist in pinhole_configs:
        model_rate = u.Quantity([
            photon_rate_per_pixel(
                T_hemisphere=T,
                T_pinhole=T_pinhole,
                width_pinhole=width,
                length_pinhole=length,
                dist_pinhole=dist,
                nu_det_cuton=nu_det_cuton,
                nu_det_cutoff=nu_det_cutoff,
                gain_det=gain,
            )
            for T in T_hemisphere_array
        ])
        ax.semilogy(T_hemisphere_array.value, model_rate.value, label=f'Model: {label}')

    # reference lines (as in radiometry_mct.main())
    max_adu_rate = saturation_counts / frame_time
    #ax.axhline(y=max_adu_rate, color='r', linestyle='--', label='Max ADU rate')
    ax.axhline(y=readout_noise_up_limit, color='k', linestyle='--', alpha=0.5,
               label='Approx. upper limit to read noise')
    ax.axhline(y=3*readout_noise_up_limit, color='k', linestyle='--', alpha=1,
               label='3x upper limit to read noise')
    ax.axvline(x=T_hemisphere.value, color='gray', linestyle=':', label=f'Actual T_hemisphere')

    # --- data: median CDS rate per window, spread slightly in x so the points don't overlap ---
    median_rate = np.array(median_cds_array) / t_int.to(u.s).value
    sigma_rate = np.array(sigma_mad_array) / t_int.to(u.s).value
    x_offsets = np.linspace(-1.5, 1.5, len(number_array))

    first_point = True
    for num, rate, err, dx in zip(number_array, median_rate, sigma_rate, x_offsets):
        if rate <= 0:
            print(f'  Window {num}: median rate {rate:.3g} ADU/s <= 0; not shown on log axis')
            continue
        x = T_hemisphere.value + dx
        ax.errorbar(x, rate, yerr=err, fmt='o', color='tab:purple', ecolor='tab:purple',
                    markersize=5, capsize=3,
                    label='Data: median CDS / t_int (MAD sigma)' if first_point else None)
        ax.annotate(str(num), xy=(x, rate), xytext=(4, 4), textcoords='offset points',
                    fontsize=8, color='tab:purple')
        first_point = False

    ax.set_xlabel(f'Temperature of hemisphere ({T_hemisphere_array.unit})')
    ax.set_ylabel('ADU/s per pixel')
    ax.set_ylim(1e-6, 1e10)
    ax.set_xlim(np.min(T_hemisphere_array.value), np.max(T_hemisphere_array.value))
    ax.grid(True, which='both')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title(f'Measured median CDS vs. model\n'
                 f'gain = {gain} e/ADU, t_int = {t_int}, '
                 f'T_pinhole = {T_pinhole}, T_hemisphere = {T_hemisphere}')
    plt.tight_layout()

    if file_name_write is not None:
        plt.savefig(file_name_write)
        plt.close()
    else:
        plt.show()


data_dir_parent = ('/Users/eckhartspalding/Documents/job_science/postdoc_eth/'
             'nice/mct_detector/troubleshooting/baseline_frames_detector_good_cable/'
             'CDSReference/')

window_01_subdir = '20261103105809'
window_02_subdir = '20261103110601'
window_03_subdir = '20261103111003'
window_04_subdir = '20261103110104'
window_05_subdir = '20261103110733'
window_06_subdir = '20261103111121'
window_07_subdir = '20261103110207'
window_08_subdir = '20261103110308'
window_09_subdir = '20261103110408'

windows_list = [window_01_subdir, window_02_subdir, window_03_subdir, window_04_subdir, window_05_subdir, window_06_subdir, window_07_subdir, window_08_subdir, window_09_subdir]

# inputs for the data-vs-model comparison: FILL THESE IN (the comparison plot is skipped while any is None)
gain_det = 8             # detector gain (e/ADU), e.g. 2.5
t_int = 0.156160                # integration time between the two CDS reads, e.g. 1.47528 * u.s
T_pinhole_actual = 161     # actual pinhole temperature, e.g. 167 * u.K
T_hemisphere_actual = 60  # actual hemisphere temperature, e.g. 90 * u.K

def main():

    # initialize outside the loop so values accumulate across windows
    median_cds_array = []
    std_cds_array = []
    sigma_mad_array = []
    frac_bad_array = []
    number_array = []

    for number_window, window_subdir in enumerate(windows_list, start=1):

        print(f'Window {number_window}:')
        median_cds, std_cds, frac_bad, sigma_mad = read_cds_frames(
            input_dir = data_dir_parent + window_subdir,
            title_plot = window_subdir,
            file_name_write = str(number_window) + '_' + window_subdir + '.png',
            number_window = number_window
        )

        median_cds_array.append(median_cds)
        std_cds_array.append(std_cds)
        sigma_mad_array.append(sigma_mad)
        frac_bad_array.append(frac_bad)
        number_array.append(number_window)

    make_bar_plot(array = median_cds_array, number_array = number_array,
                  std_array = sigma_mad_array, std_array_2 = std_cds_array,
                  std_label = 'MAD sigma', std_label_2 = 'np.std',
                  frac_bad_array = frac_bad_array)

    make_bar_plot(array = frac_bad_array, number_array = number_array,
                  ylabel = 'Bad pixel fraction',
                  title = 'Bad pixels per window (negative, or beyond +-5 sigma)',
                  bar_label_fcn = lambda val: f'{100. * val:.0f}%')

    # compare with the radiometric model
    model_inputs = {'gain_det': gain_det, 't_int': t_int,
                    'T_pinhole_actual': T_pinhole_actual, 'T_hemisphere_actual': T_hemisphere_actual}
    missing = [name for name, val in model_inputs.items() if val is None]
    if missing:
        print(f'Skipping data-vs-model plot; set these inputs first: {", ".join(missing)}')
    else:
        plot_data_vs_model(median_cds_array = median_cds_array,
                           sigma_mad_array = sigma_mad_array,
                           number_array = number_array,
                           gain = gain_det,
                           t_int = t_int,
                           T_pinhole = T_pinhole_actual,
                           T_hemisphere = T_hemisphere_actual)



if __name__ == '__main__':
    main()
