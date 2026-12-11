import os
from pathlib import Path

HOME_DIR = Path(__file__).resolve().parents[1]  # repository root
PATH_DATA = Path(HOME_DIR / "data")
DATA_HAZ = PATH_DATA / "hazard"
# Optional storage for large hazard files (e.g. an external drive):
# replace with e.g. Path("/path/to/external/drive/data/hazard")
DATA_HAZ_EXT = DATA_HAZ
DATA_HAZ_FOR = DATA_HAZ / "forecasts"
DATA_HAZ_OBS = DATA_HAZ / "obs"
DATA_BOND = PATH_DATA / "admin_bond"
RESULTS_DIR = Path(HOME_DIR / "results")

# general paths & constants
PATH_DATA_OSM = PATH_DATA / "osm_countries"
PATH_DATA_POP = PATH_DATA / "worldpop"
PATH_DATA_EXP = PATH_DATA / "exposures"
PATH_DATA_CIMA = DATA_HAZ / "cima/flood_maps"
PATH_DEPS = PATH_DATA / "dependencies"
PATH_IMPACTS = PATH_DATA / "impacts"
PATH_FRICTION = PATH_DATA / "2020_walking_only_friction_surface.geotiff"
PATH_SAVE_NW = RESULTS_DIR / "networks"
PATH_INFRAS = RESULTS_DIR / "infras"
PATH_FIGS = RESULTS_DIR / "figures"
PATH_NW_RES = RESULTS_DIR / "cascade_results"
PATH_UNSEQUA = RESULTS_DIR / "unsequa"

# filenames & URLs
HEALTHCARE_PUB_FN = "sub-saharan_health_facilities.xlsx"
GRIP_ROADS_FN = "GRIP4_Region3_vector_shp/GRIP4_region3.shp"
GHSL_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
HEALTHSITES_URL = "https://healthsites.io/api/v3/facilities/"
