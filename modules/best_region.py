# Find the rectangular region of a bad pixel mask that has the fewest bad pixels, for a given
# region size (size_y, size_x). Every possible position of the region on the mask is checked,
# using a summed-area table (integral image) so that the bad-pixel count at all positions is
# computed in one pass.
#
# If several positions tie for the fewest bad pixels, the one whose center is closest to the
# center of the mask is chosen.
#
# The mask can be a boolean/integer array (True or nonzero = bad) or a FITS file such as the
# ones written by bad_pix.py (uint8, 1 = bad, 0 = good). Non-finite values count as bad.
#
# Usage as a module, e.g.:
#   import sys; sys.path.insert(0, '/path/to/nice/modules')
#   from best_region import find_best_region, plot_best_region
#   region = find_best_region(mask, size=(256, 256))
#   cutout = frame[region['slice']]
#   plot_best_region(mask, region, file_name_write='best_region.png')
#
# Usage from the command line:
#   python best_region.py MASK.fits --size_y 256 --size_x 256 --dir_write ./out/

import argparse
import os

from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# regions larger than this (pix, along either side) get no pixel grid in the blow-up,
# since the grid lines would cover the pixels
GRID_MAX_DEFAULT = 512

# contours on the density map (in percent of the region's pixels that are bad): dashed at
# every whole percentage point up to and including PCT_DASHED_MAX, then solid every
# PCT_SOLID_STEP above it (e.g. 1, 2, ..., 10% dashed; 20, 30, ...% solid)
PCT_DASHED_MAX = 10.
PCT_SOLID_STEP = 10.


def load_mask(mask):
    '''
    Get a bad pixel mask as a boolean array

    INPUTS:
    mask (str or ndarray): FITS file name, or 2D array (True or nonzero = bad)

    OUTPUTS:
    mask_bool (ndarray[bool]): True where a pixel is bad (non-finite values count as bad)
    '''
    if isinstance(mask, str):
        mask = np.squeeze(fits.getdata(mask))

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f'Mask must be 2D; got shape {mask.shape}')

    if mask.dtype == bool:
        return mask.copy()

    mask = mask.astype(np.float64)
    return ~np.isfinite(mask) | (mask != 0)


def bad_pixel_counts(mask_bool, size):
    '''
    Number of bad pixels in a region of a given size, at every position on the mask

    INPUTS:
    mask_bool (ndarray[bool]): True where a pixel is bad
    size (tuple[int, int]): (size_y, size_x) of the region (pix)

    OUTPUTS:
    counts (ndarray[int]): shape (ny - size_y + 1, nx - size_x + 1); counts[y0, x0] is the
        number of bad pixels in mask_bool[y0:y0 + size_y, x0:x0 + size_x]
    '''
    size_y, size_x = int(size[0]), int(size[1])
    ny, nx = mask_bool.shape
    if size_y < 1 or size_x < 1:
        raise ValueError(f'Region size must be >= 1 in each dimension; got {size}')
    if size_y > ny or size_x > nx:
        raise ValueError(f'Region size {size} is larger than the mask {mask_bool.shape}')

    # summed-area table, padded with a row and column of zeros: sat[y, x] = sum of mask[:y, :x]
    sat = np.zeros((ny + 1, nx + 1), dtype=np.int64)
    sat[1:, 1:] = np.cumsum(np.cumsum(mask_bool, axis=0, dtype=np.int64), axis=1)

    counts = (sat[size_y:, size_x:]
              - sat[:ny - size_y + 1, size_x:]
              - sat[size_y:, :nx - size_x + 1]
              + sat[:ny - size_y + 1, :nx - size_x + 1])

    return counts


def find_best_region(mask, size, verbose=True):
    '''
    Find the region of a given size on a bad pixel mask that has the fewest bad pixels

    INPUTS:
    mask (str or ndarray): FITS file name, or 2D array (True or nonzero = bad)
    size (tuple[int, int]): (size_y, size_x) of the region (pix)
    verbose (bool): print a summary

    OUTPUTS:
    region (dict):
        'y0', 'x0' (int): lower-left (lowest-index) pixel of the region
        'y1', 'x1' (int): one past the upper-right pixel, so the region is mask[y0:y1, x0:x1]
        'slice' (tuple[slice, slice]): (slice(y0, y1), slice(x0, x1)), for indexing frames
        'size' (tuple[int, int]): (size_y, size_x)
        'n_bad' (int): number of bad pixels in the region
        'frac_bad' (float): fraction of pixels in the region that are bad
        'n_tied' (int): number of positions with the same (fewest) number of bad pixels
        'counts' (ndarray[int]): bad-pixel count at every position, from bad_pixel_counts()
    '''
    mask_bool = load_mask(mask)
    size_y, size_x = int(size[0]), int(size[1])
    ny, nx = mask_bool.shape

    counts = bad_pixel_counts(mask_bool, (size_y, size_x))
    n_bad_min = counts.min()

    # among the positions tied for fewest bad pixels, take the one closest to the mask center
    y_tied, x_tied = np.nonzero(counts == n_bad_min)
    dist2 = ((y_tied + (size_y - 1) / 2. - (ny - 1) / 2.) ** 2
             + (x_tied + (size_x - 1) / 2. - (nx - 1) / 2.) ** 2)
    i_best = np.argmin(dist2)
    y0, x0 = int(y_tied[i_best]), int(x_tied[i_best])

    region = {
        'y0': y0,
        'x0': x0,
        'y1': y0 + size_y,
        'x1': x0 + size_x,
        'slice': (slice(y0, y0 + size_y), slice(x0, x0 + size_x)),
        'size': (size_y, size_x),
        'n_bad': int(n_bad_min),
        'frac_bad': float(n_bad_min) / (size_y * size_x),
        'n_tied': int(len(y_tied)),
        'counts': counts,
    }

    if verbose:
        print(f'Mask: shape {mask_bool.shape}, {np.sum(mask_bool)} bad pix '
              f'({100. * np.mean(mask_bool):.3f}%)')
        print(f'Best {size_y}x{size_x}-pix (y, x) region: [{y0}:{y0 + size_y}, {x0}:{x0 + size_x}]')
        print(f'  {region["n_bad"]} bad pix ({100. * region["frac_bad"]:.3f}%)')
        print(f'  worst position has {counts.max()} bad pix; median position {np.median(counts):.0f}')
        if region['n_tied'] > 1:
            print(f'  {region["n_tied"]} positions tie for fewest bad pix; took the one closest to '
                  f'the mask center')

    return region


def plot_best_region(mask, region, file_name_write, title_plot=None, grid_max=GRID_MAX_DEFAULT,
                     pct_dashed_max=PCT_DASHED_MAX, pct_solid_step=PCT_SOLID_STEP):
    '''
    Plot, side by side (left to right):
      1.) the bad pixel mask with the best region outlined,
      2.) a density map of the percentage of the region's pixels that are bad, at every
          position, with white contours (also in percent) and its colorbar,
      3.) a blow-up of the best region, with a grid between pixels so that contiguous bad
          (or good) pixels show up individually.
    Bad-pixel numbers are given both as absolute counts and as percentages; the density-map
    title states how it was made.

    The three panels are placed at fixed, equal-sized positions on the figure (no
    tight_layout), so their sizes don't depend on how many lines their titles have.

    INPUTS:
    mask (str or ndarray): FITS file name, or 2D array (True or nonzero = bad)
    region (dict): from find_best_region()
    file_name_write (str): file to write the plot to
    title_plot (str or None): overall title of the plot
    grid_max (int): no pixel grid is drawn in the blow-up if either side of the region is
        larger than this (pix)
    pct_dashed_max (float): dashed contours at every whole percentage point from 0 up to and
        including this
    pct_solid_step (float): solid contours every this many percent above pct_dashed_max
    (only contour levels strictly between the map's min and max are drawn)

    OUTPUTS:
    None (saves a plot)
    '''
    mask_bool = load_mask(mask)
    ny, nx = mask_bool.shape
    size_y, size_x = region['size']
    y0, x0 = region['y0'], region['x0']
    y1, x1 = region['y1'], region['x1']
    counts = region['counts']

    n_pix_mask = mask_bool.size
    n_bad_mask = int(np.sum(mask_bool))
    n_pix_region = size_y * size_x

    def pct(n, n_tot):
        return 100. * n / n_tot

    # bad = red, good = light gray
    rgb = np.full(mask_bool.shape + (3,), 0.8)
    rgb[mask_bool] = [1., 0., 0.]

    # --- fixed layout: three equal, square panels (in inches), with the top part of the
    # figure kept free for the titles; positions are in figure fractions. The colorbar of
    # the (middle) density map sits between the middle and right panels. ---
    fig_w, fig_h = 30., 11.
    panel_in = 7.2                              # side of each panel (inches)
    panel_w, panel_h = panel_in / fig_w, panel_in / fig_h
    panel_bottom = 0.07
    left_mask, left_density, left_blowup = 0.04, 0.33, 0.73
    cbar_left, cbar_w = left_density + panel_w + 0.008, 0.01

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_mask = fig.add_axes([left_mask, panel_bottom, panel_w, panel_h])
    ax_density = fig.add_axes([left_density, panel_bottom, panel_w, panel_h])
    ax_blowup = fig.add_axes([left_blowup, panel_bottom, panel_w, panel_h])
    cax = fig.add_axes([cbar_left, panel_bottom, cbar_w, panel_h])

    # --- 1.) full mask, best region outlined ---
    ax_mask.imshow(rgb, origin='lower', interpolation='nearest')
    # pixel centers are at integer coordinates, so pixel edges are at -0.5
    ax_mask.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), size_x, size_y,
                                fill=False, edgecolor='blue', linewidth=2))
    ax_mask.set_xlabel('x (pix)')
    ax_mask.set_ylabel('y (pix)')
    ax_mask.set_title(f'Bad pixels (red) in the {ny}x{nx}-pix mask: '
                      f'{n_bad_mask} of {n_pix_mask} pix ({pct(n_bad_mask, n_pix_mask):.3f}%)\n'
                      f'Best {size_y}x{size_x}-pix region (blue), [y {y0}:{y1}, x {x0}:{x1}]:\n'
                      f'{region["n_bad"]} of {n_pix_region} pix bad '
                      f'({pct(region["n_bad"], n_pix_region):.3f}%)'
                      + (f'; {region["n_tied"]} positions tied,\ntook the one closest to the mask center'
                         if region['n_tied'] > 1 else ''),
                      fontsize=10)

    # --- 2.) density map, percentage of the region's pixels that are bad vs. position of the
    # region's center ---
    pct_map = pct(counts, n_pix_region)
    # each map value is plotted at the center of its box (not its lower-left corner), so the
    # map lines up with the mask: element [j, i] (box with lower-left pixel (y=j, x=i)) goes
    # at (x = i + off_x, y = j + off_y)
    off_y, off_x = (size_y - 1) / 2., (size_x - 1) / 2.
    x_map = np.arange(counts.shape[1]) + off_x
    y_map = np.arange(counts.shape[0]) + off_y
    # aspect='auto' so the panel keeps the same square shape as the others
    im = ax_density.imshow(pct_map, origin='lower', interpolation='nearest', cmap='viridis',
                           aspect='auto',
                           extent=(x_map[0] - 0.5, x_map[-1] + 0.5, y_map[0] - 0.5, y_map[-1] + 0.5))
    n_min, n_med, n_max = counts.min(), np.median(counts), counts.max()
    p_min, p_max = pct(n_min, n_pix_region), pct(n_max, n_pix_region)
    # white contours in percent (at the same box-center coordinates as the map): dashed
    # every 1% up to pct_dashed_max, solid every
    # pct_solid_step above it; only levels strictly inside the map's range are drawn
    levels_dashed = np.arange(0., pct_dashed_max + 0.5, 1.)
    levels_solid = np.arange(pct_dashed_max + pct_solid_step, 100. + 0.5 * pct_solid_step,
                             pct_solid_step)
    levels_dashed = levels_dashed[(levels_dashed > p_min) & (levels_dashed < p_max)]
    levels_solid = levels_solid[(levels_solid > p_min) & (levels_solid < p_max)]
    if len(levels_dashed) > 0:
        cs_dashed = ax_density.contour(x_map, y_map, pct_map, levels=levels_dashed, colors='white',
                                       linewidths=0.8, linestyles='dashed')
        ax_density.clabel(cs_dashed, fmt=lambda v: f'{v:.0f}%', fontsize=16, colors='white')
    if len(levels_solid) > 0:
        cs_solid = ax_density.contour(x_map, y_map, pct_map, levels=levels_solid, colors='white',
                                      linewidths=0.8, linestyles='solid')
        ax_density.clabel(cs_solid, fmt=lambda v: f'{v:.0f}%', fontsize=16, colors='white')
    has_contours = len(levels_dashed) > 0 or len(levels_solid) > 0
    # outline of the best region, in the same pixel coordinates as the mask panel; the map's
    # minimum is at its center. The axes span the whole mask, like the mask panel; the map
    # (smaller than the mask by the region size minus 1) leaves a blank border half a box wide
    ax_density.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), size_x, size_y,
                                   fill=False, edgecolor='red', linewidth=2))
    ax_density.set_xlim(-0.5, nx - 0.5)
    ax_density.set_ylim(-0.5, ny - 0.5)
    ax_density.set_xlabel('x of box center (pix)')
    ax_density.set_ylabel('y of box center (pix)')
    ax_density.set_title(f'Bad-pixel density map (% of the {size_y}x{size_x}-pix box that is bad). '
                         f'Assumptions:\n'
                         f'kernel: {size_y}x{size_x}-pix (y, x) box (top-hat, unweighted: each bad pix = 1), '
                         f'stepped by 1 pix\n'
                         f'box kept fully inside the mask (no edge padding), so map is '
                         f'{counts.shape[0]}x{counts.shape[1]} pix;\n'
                         f'plotted at the box\'s center; nonzero or non-finite mask value = bad\n'
                         f'min {p_min:.3f}% ({n_min} pix; best region in red), '
                         f'median {pct(n_med, n_pix_region):.3f}% ({n_med:.0f} pix), '
                         f'max {p_max:.3f}% ({n_max} pix) of box bad'
                         + (f';\nwhite contours in % of box bad: dashed every 1% up to '
                            f'{pct_dashed_max:g}%, solid every {pct_solid_step:g}% above'
                            if has_contours else ''),
                         fontsize=10)
    cbar = fig.colorbar(im, cax=cax)
    # mark the contour levels on the colorbar too
    for level in levels_dashed:
        cbar.ax.axhline(level, color='white', linewidth=0.8, linestyle='dashed')
    for level in levels_solid:
        cbar.ax.axhline(level, color='white', linewidth=0.8)

    # --- 3.) blow-up of the best region, in detector coordinates, with a pixel grid ---
    ax_blowup.imshow(rgb[y0:y1, x0:x1], origin='lower', interpolation='nearest',
                     extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5))
    draw_grid = max(size_y, size_x) <= grid_max
    if draw_grid:
        # thinner lines for bigger regions, so the lines don't cover the pixels
        lw_grid = min(1., 40. / max(size_y, size_x))
        ax_blowup.set_xticks(np.arange(x0 - 0.5, x1, 1.), minor=True)
        ax_blowup.set_yticks(np.arange(y0 - 0.5, y1, 1.), minor=True)
        ax_blowup.grid(which='minor', color='k', linewidth=lw_grid)
        ax_blowup.tick_params(which='minor', length=0)
    ax_blowup.set_xlim(x0 - 0.5, x1 - 0.5)
    ax_blowup.set_ylim(y0 - 0.5, y1 - 0.5)
    ax_blowup.set_xlabel('x (pix)')
    ax_blowup.set_ylabel('y (pix)')
    ax_blowup.set_title(f'Blow-up of best region [y {y0}:{y1}, x {x0}:{x1}]\n'
                        f'bad (red): {region["n_bad"]} pix '
                        f'({pct(region["n_bad"], n_pix_region):.3f}%), '
                        f'good (gray): {n_pix_region - region["n_bad"]} pix '
                        f'({pct(n_pix_region - region["n_bad"], n_pix_region):.3f}%)\n'
                        + ('black grid = pixel boundaries' if draw_grid
                           else f'no pixel grid (region > {grid_max} pix on a side)'),
                        fontsize=10)

    if title_plot is not None:
        fig.suptitle(title_plot, y=0.98)

    # high dpi so individual bad pixels are visible
    plt.savefig(file_name_write, dpi=200)
    plt.close()


def main():
    '''
    Command-line entry point: find the best region on a mask FITS file and save a plot
    '''
    parser = argparse.ArgumentParser(description='Find the region of a bad pixel mask with the '
                                                 'fewest bad pixels')
    parser.add_argument('mask_file', help='FITS bad pixel mask (nonzero = bad)')
    parser.add_argument('--size_y', type=int, required=True, help='region size in y (pix)')
    parser.add_argument('--size_x', type=int, required=True, help='region size in x (pix)')
    parser.add_argument('--grid_max', type=int, default=GRID_MAX_DEFAULT,
                        help=f'no pixel grid in the blow-up if the region is larger than this '
                             f'on a side (default {GRID_MAX_DEFAULT})')
    parser.add_argument('--pct_dashed_max', type=float, default=PCT_DASHED_MAX,
                        help=f'dashed contours every 1%% bad up to and including this '
                             f'(default {PCT_DASHED_MAX:g})')
    parser.add_argument('--pct_solid_step', type=float, default=PCT_SOLID_STEP,
                        help=f'solid contours every this many %% bad above pct_dashed_max '
                             f'(default {PCT_SOLID_STEP:g})')
    parser.add_argument('--dir_write', default='./output_best_region/')
    parser.add_argument('--file_name_plot', default=None,
                        help='default: best_region_<size_y>x<size_x>.png')
    args = parser.parse_args()

    os.makedirs(args.dir_write, exist_ok=True)

    region = find_best_region(args.mask_file, size=(args.size_y, args.size_x))

    file_name_plot = args.file_name_plot or f'best_region_{args.size_y}x{args.size_x}.png'
    file_name_png = os.path.join(args.dir_write, file_name_plot)
    plot_best_region(args.mask_file, region, file_name_write=file_name_png,
                     title_plot=os.path.basename(args.mask_file), grid_max=args.grid_max,
                     pct_dashed_max=args.pct_dashed_max, pct_solid_step=args.pct_solid_step)
    print(f'Saved {file_name_png}')


if __name__ == '__main__':
    main()
