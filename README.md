# IBF_CI_roads_health
Code to reproduce results from the publication Beyond the flood map: an open-source framework for forecasting cascading impacts of natural hazards on people and essential services (manuscript submitted to NHESS; https://doi.org/10.5194/egusphere-2026-5363).

**Repo contains**:
- src: code and helpers to run the analysis
- multiple_haz_calc.ipynb and impact_forecast_glofas.ipynb: scripts to produce impact forecasts using GloFAS.
- impact_satellite.ipynb: script to compute impacts using satellite data.
- region_plots.ipynb: code to reproduce Fig. 2 of the manuscript.
- timeseries_plots.ipynb: code to reproduce Fig. 3 and 6.
- impact_forecast_glofas.ipynb: code to reproduce Fig. 4, C1, I1, J1, K1, L1
- timeseries_proba_plot.ipynb: code to reproduce Fig. 5 and E1.
- glofas_discharge.ipynb: code to reproduce panels e and f of Fig. 5 and Fig. E1 and F1.
- plot_flood_extent_Somalia.ipynb and plot_flood_extent_Sudan.ipynb: code to reproduce Fig. M1, N1, and O1.
- unsequa_calc.py: code to reproduce the uncertainty and sensitivity analysis.
- comparison_survey.ipynb: code to reproduce Fig. 9, 10 and K1.
- sens.ipynb: code to reproduce the Tab. C1.
- forecast_maps.ipynb: maps of forecast impacts, including the native-resolution Somalia runs computed with multiple_haz_calc.ipynb.
- network_unsequa_test.ipynb: interactive version of the uncertainty and sensitivity analysis of unsequa_calc.py, for testing its set-up.
- prepare_glofas_flood_data.ipynb: downloads GloFAS discharge and computes the flood depth maps (forecast and reanalysis) used by the other notebooks.

**Instructions to run the code**:

Check-out the branch https://github.com/CLIMADA-project/climada_petals/tree/nw_update-glofasv4 of the CLIMADA project and follow the installation instructions
https://climada-python.readthedocs.io/en/v6.1.0/getting-started/install.html.

**Input data**:

The input data is not included in this repository. The code expects it in a `data/` folder at the repository root (paths are set in `src/data.py`); results and figures are written to `results/`.
- `data/hazard`: GloFAS flood depth maps (forecasts and reanalysis) and satellite flood observations. The GloFAS flood maps can be produced with prepare_glofas_flood_data.ipynb, which downloads GloFAS discharge from the Copernicus Climate Data Store (a CDS account is required). See the tutorial of the CLIMADA GloFAS river flood module for the set-up: https://github.com/CLIMADA-project/climada_petals/blob/nw_update-glofasv4/doc/tutorial/climada_hazard_glofas_rf.ipynb.
- `data/exposures`, `data/osm_countries`: population (WorldPop, GHSL), health facility and road data (OpenStreetMap, healthsites.io, GRIP).
- `data/admin_bond`: administrative boundaries.
- `data/dependencies`: dependency tables between infrastructure types.
- `data/2020_walking_only_friction_surface.geotiff`: global walking-only friction surface (Malaria Atlas Project, 2020).

**API keys**:

Some data sources need personal API keys, which are read from a `.env` file and never stored in the code.
Copy `.env.example` to `.env` (in the repo root or a parent folder) and fill in your own keys:
- `HEALTHSITES_API_KEY` ([healthsites.io](https://healthsites.io)): needed to download health facility data the first time it is used.
- `STADIA_API_KEY` ([Stadia Maps](https://stadiamaps.com)): only needed for the optional Stamen basemap.