'''
Fuller characterization of the MCT detector (from dev_notebooks/fuller_charzn_comparison_old.ipynb)

Each test lives in its own standalone module in modules/charzn_*.py, with its input files set there.
Switch tests on/off below; any combination works.
'''

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'modules'))

import charzn_bad_pix
import charzn_best_region
import charzn_integration_times
import charzn_read_noise
import charzn_gain
import charzn_ramp_display
import charzn_well_depth
from charzn_utils import DEFAULT_OUT_DIR

# --- choose what to run ---
RUN_BAD_PIX = False             # bad pixel masks, 2020 vs. 2026
RUN_BEST_REGION = False         # best 200x200 region for spectra, and bad pix in a 150x5 footprint
RUN_INTEGRATION_TIMES = False   # integration time vs. subarray size
RUN_READ_NOISE = True          # read noise from one CDS frame
RUN_READ_NOISE_MULTI = True    # read noise vs. number of reads fitted, from differences between exposures
RUN_READ_NOISE_BLOCKS = True   # read noise vs. number of reads fitted, reference pixels, blocks within one ramp
RUN_GAIN = False               # gain (stub, not implemented yet)
RUN_RAMP_DISPLAY = False       # display of up-the-ramp reads (stub, not implemented yet)
RUN_WELL_DEPTH = False         # well depth (stub, not implemented yet)

SHOW_PLOTS = False             # also show plots interactively (they are always saved)
OUT_DIR = DEFAULT_OUT_DIR      # scripts/mct_charzn/output_20261209_fuller_charzn


if __name__ == '__main__':
    if RUN_BAD_PIX:
        charzn_bad_pix.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_BEST_REGION:
        charzn_best_region.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_INTEGRATION_TIMES:
        charzn_integration_times.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_READ_NOISE:
        charzn_read_noise.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_READ_NOISE_MULTI:
        charzn_read_noise.run_multi(OUT_DIR, show=SHOW_PLOTS)
    if RUN_READ_NOISE_BLOCKS:
        charzn_read_noise.run_ramp_blocks(OUT_DIR, show=SHOW_PLOTS)
    if RUN_GAIN:
        charzn_gain.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_RAMP_DISPLAY:
        charzn_ramp_display.run(OUT_DIR, show=SHOW_PLOTS)
    if RUN_WELL_DEPTH:
        charzn_well_depth.run(OUT_DIR, show=SHOW_PLOTS)
