# Case 24: check of the baseline of case 25 with 1D equivalent currents

Method: 1D spherical elementary current systems (SECS) of Vanhamäki, Amm and Viljanen (2003). Every web page and
paper is in `REFERENCES.md`.

## Tests

1. **Quiet interval.** The baseline of case_25 is the mean over a 3 h quiet interval, chosen with all the
   stations of the data file. It is compared with the baseline that FMI computes online, and with the one that
   the same rule gives when only the stations of the magnetometer chain choose the interval.
2. **1D equivalent currents** over the chain of the paper (NAL LYR HOR BJN SOR MAS MUO PEL OUJ HAN NUR TAR), on
   the whole day, with both baselines.
3. **Code check.** The artificial currents of the paper are reproduced.

## Run

```
./run.sh                      # tests 1, 3 and 2; output in results/log.txt
./run_postprocess.sh          # figures in results/figures
python ../tests/test_secs_1d.py   # the formulas against a Biot-Savart integral
```

`data/` already holds the inputs. To download them again:

```
./download_IMAGE_magnetometer_data.sh   # magnetometers
./download_FMI_baselines.sh             # FMI's baselines, the reference of test 1
./download_FMI_currents.sh              # FMI's equivalent currents, shown for comparison
```

No GPU is needed.

## Independence from case_25

This case imports nothing from case_25 and reads none of its files. The baseline rule
(`preprocess_baselines.py`) and the readers (`image_data.py`) are copies. **A change to case_25's baseline rule must
be copied here**, or this case keeps checking the old one.

## References in the figures

Every figure names its sources at the bottom, with a link.

- **10 May 2024: the 1D reference is missing**, and the figures say so at the top. FMI's 1D online tool no longer
  runs. [FMI's current online tool](https://space.fmi.fi/MIRACLE/iono_1D.php) is shown for comparison only: it
  uses a 2D method with all IMAGE stations (eastward part at 22.06° E, 1 min).
- **FMI's 2D currents cannot be reconstructed exactly, so this case uses the 1D method.** Missing: the SVD cutoff, the
  stations that the online tool uses, and its grid (it reaches 80° N, the one of the manual 79.4° N). Pulkkinen et
  al. (2003), which FMI cites for the 2D method, was not read (the publisher refused the download); it may give
  some of these: <https://doi.org/10.1029/2001JA005085>.
- X baselines (`quiet_window_difference`): reference FMI's online values. Y and Z have none.
- Code check: the 1D SECS curves of Fig. 3 of [Vanhamäki et al. (2003)](https://doi.org/10.1186/BF03352468).

## Method (files)

0. `preprocess_baselines.py` (test 1): quiet interval and baseline with the rule of case_25, for both sets of
   stations; comparison with FMI; data of the chain without each baseline. Data read with `image_data.py`.
1. `check_synthetic_currents.py` (test 3): Gaussian currents, their field at the chain stations, the currents back,
   the error of eq. (11). Figure `synthetic_currents.pdf`: paper and this code, and their difference.
2. `main.py` (test 2): equivalent currents with `secs_1d.py`; only X (north) is fitted. Parameters at the top.
3. `postprocess.py`, colors and links in `figure_style.py`:
   - `equivalent_currents_<date>.pdf`: for each baseline a page of maps (time and latitude, this code above
     FMI) and a page of profiles at some times (both curves).
   - `integrated_currents_<date>.pdf`: total eastward and westward current, one page for each baseline.
   - `quiet_window_difference_<date>.pdf`: what changes from one baseline to the other.

## Parameters

From the paper: elementary systems every 0.35° up to 5° beyond the chain, at 100 km; singular values below 0.015 of
the largest dropped; geographic coordinates; X only.

Not fixed by the paper:

- 500 terms of the Legendre series ("several hundred, usually about 200"). 200 terms change the currents by
  0.02 %.
- Currents are given half way between the elementary systems (their current jumps at a system), from 57.26° to
  79.56°, the range of the 1D SECS curves of Fig. 3. The integrated currents use the same range.
- Amplitude, latitude and width of the test currents are not printed in the paper. They are read from the vector
  curves of Fig. 3, as are the paper's own results (`data/Vanhamaki2003_Fig3_1DSECS.csv`).
- Earth radius 6371.0088 km, as in case_25.

## Results for 10 May 2024

**Test 1.** case_25's X baseline agrees with FMI's within 0.05 nT at all 52 stations (quiet 05-08 UT). FMI gives
only X, so Y and Z are not checked against it.

The quiet interval depends on the stations: with the 12 chain stations it is 08-11 UT, here and at FMI. Between the
two intervals the baselines of the chain differ by up to 90 nT (X), 89 nT (Y) and 128 nT (Z).

At 17:00 UT, the time case_25 simulates (medians over the 52 stations of the absolute values, nT):

| | X | Y | Z |
|---|---|---|---|
| data of case_25 | 23 | 67 | 39 |
| change with the other interval | 25 | 48 | 20 |

**Test 2.** The other interval shifts the equivalent current by the same amount at every time: up to 229 A/km
(westward, at 76.5°), at most 60 A/km south of 70°. The largest current of the day is about 5300 A/km.

The mean current inside a quiet interval is zero by construction (the baseline is a mean and the method is linear),
so small currents there do not show that a baseline is right.

**Test 3.**

| case | A | B | C | D |
|---|---|---|---|---|
| error of the paper, Table 1 (%) | 0.5 | 3.8 | 5.6 | 1.9 |
| error of this code (%) | 0.5 | 3.8 | 5.8 | 1.9 |

The currents differ from the paper's curves by at most 0.04 A/m, with a peak of 1 A/m.
