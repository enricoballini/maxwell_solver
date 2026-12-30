# Sources of case 24

All web pages were read on 2026-12-30.

## Papers, in `papers/`

| File | Reference | Used here |
|---|---|---|
| `Vanhamaki2003_EPS55_613.pdf` | Vanhamäki, H., Amm, O., Viljanen, A. (2003). One-dimensional upward continuation of the ground magnetic field disturbance using spherical elementary current systems. *Earth Planets Space* 55, 613–625. <https://doi.org/10.1186/BF03352468> | **The method.** Eq. (4) current; eqs. (6), (7) ground field; eqs. (8), (9) inversion; eq. (10) test currents; eq. (11) error; Sec. 4.1 parameters; Fig. 2 station chain; Fig. 3 and Table 1 test results |
| `VanhamakiJuusola2020_SECS_chapter.pdf` | Vanhamäki, H., Juusola, L. (2020). Introduction to Spherical Elementary Current Systems. In: Dunlop, M. W., Lühr, H. (eds.), *Ionospheric Multi-Spacecraft Analysis Tools*, ISSI Scientific Report Series 17, 5–33. <https://doi.org/10.1007/978-3-030-26732-2_2> | Cross-check of the formulas: Sec. 2.9, eqs. (2.38), (2.40), (2.41) |
| `Amm1997_JGG49_947.pdf` | Amm, O. (1997). Ionospheric elementary current systems in spherical coordinates and their application. *J. Geomag. Geoelectr.* 49, 947–955. <https://doi.org/10.5636/jgg.49.947> | Background: the elementary systems that the 1D version integrates over longitude |
| `AmmViljanen1999_EPS51_431.pdf` | Amm, O., Viljanen, A. (1999). Ionospheric disturbance magnetic field continuation from the ground to the ionosphere using spherical elementary current systems. *Earth Planets Space* 51, 431–440. <https://doi.org/10.1186/BF03352247> | Background: the 2D method, not used in the code |

The PDFs come from link.springer.com and, for Amm (1997), from www.jstage.jst.go.jp.

## Web pages: which method

| Page | What it says |
|---|---|
| <https://space.fmi.fi/image/www/index.php?page=equiv_currents_1D> | The starting page. It has no method: it sends to `iono_1D.php` and `iono_2D.php`. A commented-out part describes the older 1D method and links the upward continuation page |
| <https://space.fmi.fi/MIRACLE/iono.html> | Older 1D online tool: currents vary only north–south, only the east–west component, at 100 km. Its form posts to `cgi-bin/miracle/1DCurr.pl`, which answers "404 not found" |
| <http://space.fmi.fi/MIRACLE/MIRACLE_analysis_tools_1DContinuation_00.html> | 1D upward continuation: a Fourier version (Mersmann et al. 1979) and a 1D SECS version (Vanhamäki et al. 2003). **This case is the 1D SECS version** |
| <https://space.fmi.fi/MIRACLE/?page=methods> | List of the current FMI tools |
| <https://space.fmi.fi/MIRACLE/iono_1D.php> | Current "1D" tool: a slice at 22° E of 2D equivalent currents. Shown in the figures for comparison only (not a 1D reference), downloaded by `download_FMI_currents.sh`. Its files ask for due credit to FMI in publications |
| <https://space.fmi.fi/MIRACLE/iono_2D.php> | 2D tool. Not used |
| <https://space.fmi.fi/MIRACLE/ECLATandMIRACLE/Manual.pdf> | Manual of the 2D currents behind `iono_1D.php` (van de Kamp, Juusola, Kauristie 2012). Read to know what the comparison curves are |
| <https://space.fmi.fi/MIRACLE/images/1DC_input_example.jpg> | Example input of the older tool: the chain of the paper without TAR |

## Web pages: baseline

| Page | What it says or does |
|---|---|
| <https://space.fmi.fi/image/www/index.php?page=il_index> | Electrojet indicators: the rule for the quiet interval |
| <https://space.fmi.fi/image/www/il_index_panel.php> | The online tool; "Instructions" gives the full rule. Its "Indicators data file" holds the baseline period and the X baseline of every station |
| <https://space.fmi.fi/image/www/il_index_generate.php> | The address `download_FMI_baselines.sh` sends its request to |
| <https://space.fmi.fi/image/www/js/il_index.js> | Names of the fields of that request |
| <https://space.fmi.fi/image/www/station_selection.html> | Format of the station list of that request |

The files do not state the unit of the baseline values. They are read as 0.1 nT, which is what matches the data.

## Magnetometer data and its terms

- Data: <https://space.fmi.fi/image/www/data_download.php>, instructions
  <https://space.fmi.fi/image/www/wget_instructions.php>, downloaded by
  `download_IMAGE_magnetometer_data.sh`.
- Terms: <https://space.fmi.fi/image/www/index.php?page=rules_of_road>. Licenses are CC BY 4.0 (FMI stations) or
  CC BY-NC 4.0 (for example the TGO stations). A publication or presentation that uses the data should carry the
  acknowledgement given on that page.
