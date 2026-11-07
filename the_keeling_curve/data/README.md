# NOAA GML Atmospheric Carbon Dioxide Record (Mauna Loa Observatory)

## 1. Overview & Source
- **Provider**: NOAA Global Monitoring Laboratory (GML) & Scripps Institution of Oceanography (SIO).
- **Source File URL**: `https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt`
- **Download Date**: Recorded as October 9, 2026.
- **Storage Rules**: The file in `data/raw/` is read-only and preserved permanently without modification.
- **Processed File**: `data/processed/co2_mm_mlo.txt` contains data starting May 1974. The main package defaults to `data/raw/co2_mm_mlo.txt` to cover the full Keeling Curve from March 1958.

## 2. Citation Requirements
As requested by NOAA GML and C. David Keeling (Scripps):
> *Lan, X., K.W. Thoning, and E.J. Dlugokencky (2026): Trends in globally-averaged and Mauna Loa atmospheric carbon dioxide. NOAA Global Monitoring Laboratory, doi:10.15138/9n0t-1739.*
> *Keeling, C.D., S.C. Piper, R.B. Bacastow, M. Wahlen, T.P. Whorf, M. Heimann, and H.A. Meijer (2001): Exchanges of atmospheric CO2 and 13CO2 with the terrestrial biosphere and oceans from 1978 to 2000. SIO Reference Series, No. 01-06.*

## 3. Column Format and Units
The data file has 8 whitespace-delimited columns:
1. `year`: 4-digit calendar year (1958 - 2026).
2. `month`: Month of observation (1 - 12).
3. `decimal_date`: Fractional year coordinate, corrected to the center of each month.
4. `average`: Monthly average $CO_2$ dry-air mole fraction in micromoles per mole (**ppm**).
5. `deseasonalized`: Monthly average with estimated average seasonal cycle removed (ppm).
6. `ndays`: Number of days in the month with valid measurement averages. (-1 indicates Scripps Institution interpolated data prior to May 1974).
7. `sdev`: Daily standard deviation (ppm). (-9.99 indicates Scripps or interpolated data).
8. `unc`: Uncertainty of the monthly mean (ppm). (-0.99 indicates Scripps data).

## 4. Missing Values & Sentinels
- Sentinels of `-99.99` (or negative values for CO2) indicate missing observations.
- All monthly averages in `data/raw/co2_mm_mlo.txt` from March 1958 to September 2026 are continuous.

## 5. Known Observation Gap (Maunakea Relocation)
- **Incident**: The eruption of Mauna Loa Volcano on November 29, 2022 suspended observations at Mauna Loa Observatory.
- **Relocation**: Observations from December 2022 through July 4, 2023 were conducted at Maunakea Observatories (approx. 21 miles north, elevation 4,200m).
- **Treatment in Pipeline**: Flagged as `is_maunakea=True`. An elevation-related offset of -0.55 ppm is documented, which falls safely within natural synoptic variability and does not distort training (as training terminates at Dec 2015).
