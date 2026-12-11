import shapely
import os
import pickle
import logging
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import hashlib
import re
from pathlib import Path
import copy as cp
from climada.util import coordinates as u_coords
import rasterio
import datetime as dt
from rasterio.warp import calculate_default_transform, reproject, Resampling
from src.data import *
from src.geo import *

LOGGER = logging.getLogger(__name__)


# space
def combine_shapes(shapes):
    """
    Combine a list of shapes into a single shape.

    Parameters
    ----------
    shapes : list of shapely.geometry.Polygon
        A list of shapes to be combined.

    Returns
    -------
    combined_shape : shapely.geometry.Polygon
        A single shape that is the union of all the shapes in the input list.
    """
    return shapely.ops.unary_union([shp for shp in shapes])


def make_shape_from_bonds(bonds: list | tuple):
    """
    Create a rectangular polygon shape from bounding coordinates.

    Parameters
    ----------
    bonds : list of float
        A list containing four float values representing the bounding box
        coordinates in the order [min_x, min_y, max_x, max_y].

    Returns
    -------
    shapely.geometry.Polygon
        A rectangular polygon defined by the given bounding box coordinates.
    """

    return shapely.geometry.box(bonds[0], bonds[1], bonds[2], bonds[3])


def get_admin_shape_from_file(iso3, adm_lvl, path_to_file=None):
    """
    Generate a geometric shape for a specific region within a country.

    This function reads in a shapefile for the given ISO3 country and region, and
    returns a geometric shape representing the specified region. If no region is
    provided, the function returns the shape of the entire country.

    Args:
        iso3 (str): The ISO3 country code for which to generate the shape.
        region (str, optional): The name of the region within the country to generate the shape for.
                                If None, the shape of the entire country will be returned.
        path_to_shapes (str, optional): The file path to the shapefile containing the country and
                                        region geometries. If None, a default path based on the ISO3 code will be used.
        crs (str, optional): The coordinate reference system to use for the shapefile. Defaults to DEF_CRS.
    Returns:
        shapely.geometry.Polygon: A geometric shape representing the specified region or the entire country.
    """

    if path_to_file is None:
        path_to_file = (
            DATA_BOND
            / f"{iso3.lower()}_admin_boundaries.shp"
            / f"{iso3.lower()}_admin{adm_lvl}.shp"
        )

    admin_shapefile = gpd.read_file(path_to_file)
    return admin_shapefile


def make_region_shape(iso3, adm_level=0, regions=None, path_to_file=None, crs=DEF_CRS):
    """
    Generate a geometric shape for a specific region within a country.
    This function reads in a shapefile for the given ISO3 country and region, and
    returns a geometric shape representing the specified region. If no region is
    provided, the function returns the shape of the entire country.
    Args:
    iso3 (str): The ISO3 country code for which to generate the shape.
    adm_level (int): The administrative level for which to generate the shape.
    path_to_adm2 (str, optional): The file path to the shapefile containing the country
        and region geometries. If None, a default path based on the ISO3 code will be used.
    crs (str, optional): The coordinate reference system to use for the shapefile. Defaults to DEF_CRS.
    Returns:
    shapely.geometry.Polygon: A geometric shape representing the specified region or the entire country.
    """
    if path_to_file is not None:
        admin_shapefile = get_admin_shape_from_file(
            iso3, adm_level, path_to_file=path_to_file
        )
    else:
        if adm_level == 2:
            raise ValueError("For adm_level 2, path_to_file must be provided")
        admin_shapefile = u_coords.get_admin1_geometries(iso3)

    # crs
    if not admin_shapefile.crs:
        print(
            "Shapefile %s has no CRS defined. Setting to default %s",
            path_to_file,
            DEF_CRS,
        )
        admin_shapefile.set_crs(DEF_CRS, inplace=True)

    admin_shapefile.to_crs(crs, inplace=True)

    if adm_level == 0:
        return combine_shapes(admin_shapefile.geometry.to_list())
    else:
        if regions is None:
            return admin_shapefile
        else:
            if f"adm{adm_level}_name" in admin_shapefile.columns:
                region_col = f"adm{adm_level}_name"
            elif f"ADM{adm_level}_EN" in admin_shapefile.columns:
                region_col = f"ADM{adm_level}_EN"
            else:
                raise ValueError(
                    f"Could not find a suitable column for region names in shapefile {path_to_file}"
                )
            flt_geom = admin_shapefile.where(
                admin_shapefile[region_col].isin(regions)
            ).dropna(how="all")
            if len(flt_geom) != len(regions):
                raise ValueError(
                    f"Region(s) {[reg for reg in regions if not reg in admin_shapefile[region_col].values]} not found in country {iso3}"
                )

            return combine_shapes(flt_geom.geometry.to_list())


def crop_gdf_shape(gdf, shape):
    """
    Crop a GeoDataFrame to a specific shape.
    Args:
        gdf (geopandas.GeoDataFrame): The GeoDataFrame to be cropped.
        shape (shapely.geometry.Polygon): The shape to crop the GeoDataFrame to.
    Returns:
        geopandas.GeoDataFrame: The cropped GeoDataFrame.
    """
    return gdf[gdf.geometry.within(shape)]


## dates
def make_event_daterange(event_dates):
    """Make a daily event range from event_dates dict"""
    start_date = f"{event_dates['StartYear']}-{event_dates['StartMonth']}-{event_dates['StartDay']}"
    end_date = (
        f"{event_dates['EndYear']}-{event_dates['EndMonth']}-{event_dates['EndDay']}"
    )
    return pd.date_range(start_date, end_date)


def make_lead_time_range(event_date: str, lead_time_days: int):
    """
    Generate a range of forecast initialization dates based on an event date and lead time.

    Args:
        event_date (str): The date of the event in 'YYYY-MM-DD' format.
        lead_time_days (int): The number of lead time days to consider.

    Returns:
        pd.DatetimeIndex: A sorted DatetimeIndex of forecast initialization dates, starting from
                          the event date and going backwards by the number of lead time days.
    """

    event_date = pd.Timestamp(event_date)
    lead_time_days = np.arange(1, lead_time_days + 1)
    forecast_init_dates = pd.DatetimeIndex(
        [event_date - pd.Timedelta(days=day_lt) for day_lt in lead_time_days]
    )  # .sort_values()
    return forecast_init_dates


def load_impacts_timeseries(file_path):
    """
    Load an impacts timeseries from a pickle file.

    Parameters
    ----------
    file_path : Path or str
        Path to the pickle file containing the impacts timeseries data.

    Returns
    -------
    res_df_fcst : pd.DataFrame
        A DataFrame containing the impacts timeseries data.

    Notes
    -----
    If the file is not found or is empty, a message is printed and an empty
    DataFrame is returned.
    """
    if not file_path.exists():
        raise ValueError(f"File not found: {file_path}")
    elif file_path.stat().st_size == 0:
        raise ValueError(f"File is empty: {file_path}")
    else:
        with open(file_path, "rb") as file:
            results_ts_fcst = pickle.load(file)
    res_df_fcst = pd.DataFrame(results_ts_fcst).T
    return res_df_fcst


def repro_raster(file_path_in, file_path_out, dst_crs="EPSG:4326"):
    """
    Reproject a raster to a new coordinate reference system (CRS).

    Parameters
    ----------
    file_path_in : str
        Path to the input raster file.
    file_path_out : str
        Path to the output raster file.
    dst_crs : str, optional
        The desired CRS of the output raster, by default 'EPSG:4326'.

    Notes
    -----
    This function uses the `rasterio` library to reproject a raster from one
    coordinate reference system (CRS) to another. The output raster will have
    the same number of bands and data type as the input raster.

    The function does not perform any resampling or warping of the data, other
    than the reprojection. If you need to perform other types of transformations
    on the data, you will need to use a different function or library.

    """
    with rasterio.open(file_path_in) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        kwargs = src.meta.copy()
        kwargs.update(
            {"crs": dst_crs, "transform": transform, "width": width, "height": height}
        )

        with rasterio.open(file_path_out, "w", **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest,
                )


def find_files_with_word_in_name(directory, word, file_extension=None):
    """Function to select files with a certain word"""
    dir_path = Path(directory)
    matching_files = [
        file
        for file in dir_path.rglob("*")
        if word.lower() in file.name.lower()
        and (file_extension is None or file.suffix == file_extension)
    ]
    return matching_files


def extract_loc_name(filename, word):
    """
    Extract the location name from a filename based on a specific word.

    This function searches for a specific word in the filename and extracts
    the portion of the filename following that word, up until the first period.

    Args:
        filename (str): The name of the file from which the location name is to be extracted.
        word (str): The word to search for in the filename.

    Returns:
        str: The extracted location name.
    """

    return str(filename).split(f"{word}_")[-1].split(".")[0]


def extract_bounds(df):
    """
    Extract the bounding box coordinates from a GeoDataFrame.

    This function calculates the minimum bounding rectangle that encompasses
    all geometries in the given GeoDataFrame. It extracts the minimum and
    maximum x and y coordinates to form the bounding box.

    Args:
        df (GeoDataFrame): A GeoDataFrame containing geometries with bounds.

    Returns:
        list: A list containing the bounding box coordinates in the order
              [minx, miny, maxx, maxy].
    """

    event_bounds = (
        pd.DataFrame(
            columns=["minx", "miny", "maxx", "maxy"],
            data=[
                [
                    df.bounds["minx"].min(),
                    df.bounds["miny"].min(),
                    df.bounds["maxx"].max(),
                    df.bounds["maxy"].max(),
                ]
            ],
        )
        .values.flatten()
        .tolist()
    )
    return event_bounds


def _normalize_for_json(value):
    """Convert values to JSON-serializable structures with stable date formatting."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _normalize_for_json(v) for k, v in value.items()}
    if isinstance(value, pd.DatetimeIndex):
        return [d.date().isoformat() for d in value]
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_normalize_for_json(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return value


def _strip_volatile_fields(value, keys=None):
    """Remove non-deterministic fields from nested structures."""
    if keys is None:
        keys = {"path_dump", "path_ctr_dump", "filename", "api_key"}
    if isinstance(value, dict):
        return {
            k: _strip_volatile_fields(v, keys)
            for k, v in value.items()
            if k not in keys
        }
    if isinstance(value, (list, tuple, set)):
        return [_strip_volatile_fields(v, keys) for v in value]
    return value


def _dict_is_subset(expected, actual):
    """Return True if expected dict is a subset of actual (recursive)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                return False
            if not _dict_is_subset(value, actual[key]):
                return False
        return True
    return expected == actual


_PATH_IGNORED_KEYS = {
    "path_dump",
    "path_ctr_dump",
    "filename",
    "api_key",
    "iso3",
    "countries",
    "country",
    "region",
    "extent",
}
_HAZ_FILENAME_IGNORED_KEYS = _PATH_IGNORED_KEYS | {
    "hazard_type",
    "haz_type",
    "product",
}

_MAP_CI_TYPE_SHORT = {
    "healthcare": "hc",
    "education": "ed",
    "celltower": "ct",
    "power_plant": "pp",
    "power_line": "pl",
    "road": "rd",
    "water": "wt",
    "people": "ppl",
}


def _slugify_path_part(value):
    """Make a stable, filesystem-friendly path component."""
    value = str(value)
    value = re.sub(r"[^\w.-]+", "-", value.strip())
    value = re.sub(r"-{2,}", "-", value).strip("-_.")
    return value or "none"


def _format_dates_for_name(value):
    dates = pd.to_datetime(_normalize_for_json(value), errors="coerce")
    if isinstance(dates, pd.Timestamp):
        if pd.isna(dates):
            return _slugify_path_part(value)
        return dates.strftime("%Y-%m-%d")
    dates = pd.DatetimeIndex(dates).dropna()
    if dates.empty:
        return _slugify_path_part(value)
    if len(dates) == 1 or dates.min() == dates.max():
        return dates.min().strftime("%Y-%m-%d")
    return f"{dates.min().strftime('%Y-%m-%d')}-{dates.max().strftime('%Y-%m-%d')}"


def _flatten_params_for_path(value, prefix=""):
    """Flatten nested parameter structures into key-value labels."""
    value = _normalize_for_json(_strip_volatile_fields(value, _PATH_IGNORED_KEYS))
    if value is None:
        return []
    if isinstance(value, dict):
        parts = []
        for raw_key in sorted(value):
            key = _MAP_CI_TYPE_SHORT.get(raw_key, raw_key)
            if raw_key == "dates":
                parts.append(f"{key}-{_format_dates_for_name(value[raw_key])}")
                continue
            nested_prefix = f"{prefix}-{key}" if prefix else str(key)
            if prefix == "number":
                nested_prefix += "_"  # needed to avoid partial match with numbers
            parts.extend(_flatten_params_for_path(value[raw_key], nested_prefix))
        return parts
    if isinstance(value, list):
        label = "_".join(_slugify_path_part(v) for v in value)
    else:
        label = _slugify_path_part(value)
    return [f"{_slugify_path_part(prefix)}-{label}" if prefix else label]


def _params_to_path_part(params):
    parts = _flatten_params_for_path(params)
    if not parts:
        return "default"
    path_part = "__".join(parts)
    if len(path_part) <= 180:
        return path_part
    digest = hashlib.sha1(path_part.encode("utf-8")).hexdigest()[:12]
    return f"{path_part[:160].rstrip('-_.')}_{digest}"


def _params_to_name_part(params, ignored_keys=None, max_len=140):
    params = _strip_volatile_fields(params, ignored_keys or _PATH_IGNORED_KEYS)
    name_part = _params_to_path_part(params)
    if len(name_part) <= max_len:
        return name_part
    digest = hashlib.sha1(name_part.encode("utf-8")).hexdigest()[:12]
    return f"{name_part[: max_len - 13].rstrip('-_.')}_{digest}"


def _description_to_name_part(description, excluded_values=None):
    if not description:
        return None
    description = str(description)
    for value in excluded_values or []:
        if value is None:
            continue
        description = re.sub(
            rf"\b{re.escape(str(value))}\b", "", description, flags=re.IGNORECASE
        )
    return _slugify_path_part(description)


def _hazard_product(haz_params):
    if not isinstance(haz_params, dict):
        return "unknown"
    return _slugify_path_part(haz_params.get("product", "unknown"))


def _hazard_params_for_name(haz_params):
    return _strip_volatile_fields(haz_params or {}, _HAZ_FILENAME_IGNORED_KEYS)


def _make_result_filename(
    result_type,
    haz_params=None,
    description="",
    ext=".pkl",
    date_saved=None,
    max_filename_len=240,
    excluded_name_values=None,
):
    date_saved = date_saved or dt.date.today()
    if hasattr(date_saved, "strftime"):
        date_saved = date_saved.strftime("%d%m%Y")
    haz_name = _params_to_name_part(
        _hazard_params_for_name(haz_params), max_len=max_filename_len
    )
    stem_parts = [
        _description_to_name_part(description, excluded_name_values),
        _slugify_path_part(result_type),
        haz_name if haz_name != "default" else None,
        str(date_saved),
    ]
    stem = "_".join(part for part in stem_parts if part)
    filename = f"{stem}{ext}"
    if len(filename) <= max_filename_len:
        return filename, None

    haz_dir = _params_to_path_part(_hazard_params_for_name(haz_params))
    short_stem = "_".join(
        part
        for part in [
            _description_to_name_part(description, excluded_name_values),
            _slugify_path_part(result_type),
            str(date_saved),
        ]
        if part
    )
    return f"{short_stem}{ext}", haz_dir


def _saved_date_from_result_path(path):
    match = re.search(r"_(\d{8})(?:\.[^.]+)?$", path.name)
    if match:
        try:
            return dt.datetime.strptime(match.group(1), "%d%m%Y")
        except ValueError:
            pass
    return dt.datetime.fromtimestamp(path.stat().st_mtime)


def _region_to_path_part(region):
    if region is None:
        return "all"
    if isinstance(region, (list, tuple, set)):
        return "_".join(_slugify_path_part(r) for r in region)
    return _slugify_path_part(region)


def build_result_dir(
    save_dir,
    country,
    region,
    result_type,
    ci_params=None,
    nw_params=None,
    haz_type=None,
    haz_params=None,
):
    """Build the requested results path hierarchy."""
    result_dir = (
        Path(save_dir)
        / _slugify_path_part(country)
        / _region_to_path_part(region)
        / _slugify_path_part(result_type)
        / _params_to_path_part(ci_params)
        / _params_to_path_part(nw_params)
        / _slugify_path_part(haz_type or "unknown")
    )
    if haz_params is not None:
        result_dir = result_dir / _hazard_product(haz_params)
    return result_dir


def save_figure_with_metadata(
    fig,
    save_dir,
    figure_type,
    params,
    dpi=300,
    ext="png",
    figname="figure",
    description="",
):
    """Save a figure in a short, parameter-traceable simulation directory.

    The image always has a short name (``figure.<ext>``).  All simulation
    parameters are written once, next to it, in ``parameters.json``.  The
    directory contains country, region, figure type, infrastructure, network,
    and hazard parameter summaries. The image name stays short, while the full
    configuration is stored in ``parameters.json`` beside it.

    ``infra_params``/``ci_params``, ``haz_type``/``hazard_type``, and
    ``hazard_params``/``query`` are accepted interchangeably.  The aliasing is
    deliberate: existing notebooks use both spellings.
    """
    if not re.fullmatch(r"[A-Za-z0-9]+", ext.lstrip(".")):
        raise ValueError("ext must contain only letters and digits, for example 'png'")

    normalized = _normalize_for_json(_strip_volatile_fields(params))
    infra_params = normalized.get("infra_params") or normalized.get("ci_params") or {}
    network_params = (
        normalized.get("network_params") or normalized.get("nw_params") or {}
    )
    hazard_params = normalized.get("hazard_params") or normalized.get("query") or {}
    other_params = {
        key: value
        for key, value in normalized.items()
        if key
        not in {
            "iso3",
            "country",
            "region",
            "infra_params",
            "ci_params",
            "network_params",
            "nw_params",
            "haz_type",
            "hazard_type",
            "hazard_params",
            "query",
        }
    }
    fig_dir = (
        Path(save_dir)
        / _slugify_path_part(
            normalized.get("iso3") or normalized.get("country") or "unknown"
        )
        / _region_to_path_part(normalized.get("region"))
        / _slugify_path_part(figure_type)
        / f"infrastructure={_params_to_path_part(infra_params)}"
        / f"network={_params_to_path_part(network_params)}"
        / f"hazard={_slugify_path_part(normalized.get('haz_type') or normalized.get('hazard_type') or 'unknown')}"
        / f"product={_hazard_product(hazard_params)}"
        / f"hazard_params={_params_to_path_part(hazard_params)}"
        / f"other={_params_to_path_part(other_params)}"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    figname = _slugify_path_part(figname) if figname else "figure"
    suffix = ext.lstrip(".").lower()
    fig_path = fig_dir / f"{figname}.{suffix}"
    parameters_path = fig_dir / "parameters.json"
    manifest = {
        "figure_type": figure_type,
        "description": description,
        "parameters": normalized,
    }

    fig.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    parameters_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return fig_path, parameters_path


save_figure = save_figure_with_metadata


def find_figures_by_parameters(
    save_dir,
    figure_type=None,
    query_subset=None,
    target_date=None,
    date_start=None,
    date_end=None,
):
    """Find figures in the traceable figure directory hierarchy."""
    matches = {"figure_path": []}
    figure_exts = {".png", ".jpg", ".jpeg", ".pdf", ".svg", ".tif", ".tiff"}
    wanted_figure_dir = _slugify_path_part(figure_type) if figure_type else None
    for fig_path in Path(save_dir).rglob("figure.*"):
        if not fig_path.is_file() or fig_path.suffix.lower() not in figure_exts:
            continue
        if wanted_figure_dir and wanted_figure_dir not in fig_path.parts:
            continue
        matches["figure_path"].append(fig_path)

    return matches


# run records: every saved result is described by the parameters that produced
# it. They are written to a JSON file next to the result; results saved without
# one are described from the labels in their path instead.
_RESULT_EXTS = {".pkl", ".feather", ".zip"}
_CI_TYPE_LONG = {short: long for long, short in _MAP_CI_TYPE_SHORT.items()}
_BOOKKEEPING_KEYS = {("description",), ("saved",)}
_NOT_SET = "<not set>"
_ANY = "*"


def _metadata_path(result_path):
    """Path of the parameter record saved next to a result file."""
    return Path(result_path).with_suffix(".json")


def _write_run_metadata(
    filepath,
    result_type,
    iso3,
    region,
    hazard_type,
    ci_params,
    network_params,
    query,
    description="",
):
    """Write the full parameter set of a saved result next to it."""
    metadata = {
        "result_type": result_type,
        "iso3": iso3,
        "region": region,
        "hazard_type": hazard_type,
        "description": description,
        "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
        "ci_params": ci_params or {},
        "network_params": network_params or {},
        "query": query or {},
    }
    metadata = _normalize_for_json(_strip_volatile_fields(metadata))
    metadata_path = _metadata_path(filepath)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return metadata_path


def _flatten_params(params, prefix=(), keep_unset=False):
    """Flatten nested parameters into {(section, key, ...): value}."""
    flat = {}
    for key, value in (params or {}).items():
        if isinstance(value, dict):
            flat.update(_flatten_params(value, prefix + (str(key),), keep_unset))
        elif value is not None or keep_unset:
            flat[prefix + (str(key),)] = value
    return flat


def _date_bounds(dates):
    """First and last day of a date selection as ISO strings, (None, None) if empty."""
    if dates is None:
        return None, None
    days = pd.to_datetime(np.atleast_1d(_normalize_for_json(dates)), errors="coerce")
    days = pd.DatetimeIndex(days).dropna()
    if days.empty:
        return None, None
    return days.min().date().isoformat(), days.max().date().isoformat()


def _requested_params(
    ci_params=None,
    network_params=None,
    hazard_type=None,
    query_subset=None,
    target_date=None,
    date_start=None,
    date_end=None,
):
    """Flatten a request into {(section, key, ...): value}.

    Only the listed parameters are compared; a value of None asks for runs in
    which that parameter is not set.
    """
    query = dict(query_subset or {})
    start, end = _date_bounds(query.pop("dates", None))
    wanted = {}
    for section, values in (("ci", ci_params), ("nw", network_params), ("haz", query)):
        values = _normalize_for_json(_strip_volatile_fields(values, _PATH_IGNORED_KEYS))
        wanted.update(_flatten_params(values, (section,), keep_unset=True))
    if hazard_type is not None:
        wanted[("hazard_type",)] = hazard_type
    for key, day in (
        ("date_start", start if date_start is None else date_start),
        ("date_end", end if date_end is None else date_end),
        ("target_date", target_date),
    ):
        if day is None:
            continue
        wanted[(key,)] = _date_bounds(day)[0]
        if wanted[(key,)] is None:
            raise ValueError(f"Could not read {key}={day!r} as a date")
    return wanted


def _value_to_label(value):
    """Label under which a value is written into a result path."""
    value = _normalize_for_json(value)
    if isinstance(value, list):
        return "_".join(_slugify_path_part(v) for v in value)
    return _slugify_path_part(value)


def _label_to_value(label):
    """Read a number or boolean back from a path label, else keep the text."""
    if label in ("True", "False"):
        return label == "True"
    if "_" not in label:
        for cast in (int, float):
            try:
                value = cast(label)
            except ValueError:
                continue
            return value if np.isfinite(value) else label
    return label


def _label_from_path(tokens, key):
    """Find the label saved for a parameter among the ``key-label`` parts of a path."""
    prefix = "-".join(_MAP_CI_TYPE_SHORT.get(part, part) for part in key)
    prefix = _slugify_path_part(prefix) + "-"
    for token in tokens:
        if token.startswith(prefix):
            return token[len(prefix) :]
    return _NOT_SET


def _params_from_path(rel_parts):
    """Recover the parameters of a result saved without a parameter record.

    The path holds them as ``key-label`` parts, which is all that is known about
    such a result.
    """
    result_type, dirs = rel_parts[2], rel_parts[3:-1]
    stem = re.sub(r"_\d{8}$", "", Path(rel_parts[-1]).stem)
    description, _, haz_name = stem.partition(result_type)
    haz_parts = [*dirs[4:], haz_name.strip("_")]
    tokens = {
        "ci": dirs[0].split("__") if dirs else [],
        "nw": dirs[1].split("__") if len(dirs) > 1 else [],
        "haz": [token for part in haz_parts for token in part.split("__") if token],
    }
    params, dates = {}, None
    if len(dirs) > 2:
        params[("hazard_type",)] = dirs[2]
    if len(dirs) > 3:
        tokens["haz"].append(f"product-{dirs[3]}")

    for section in ("ci", "nw"):
        for token in tokens[section]:
            *keys, label = token.split("-", 2)
            if keys:
                keys[0] = _CI_TYPE_LONG.get(keys[0], keys[0])
                params[(section, *keys)] = _label_to_value(label)
    for token in tokens["haz"]:
        key, _, label = token.partition("-")
        if key == "dates":
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", label)
        elif key == "pp_kwargs" and "-" in label:
            subkey, _, label = label.partition("-")
            params[("haz", key, subkey)] = _label_to_value(label)
        elif label:
            params[("haz", key)] = _label_to_value(label)
    return tokens, params, dates, description.strip("_")


def _read_run(path, save_dir):
    """Describe a saved result: its file and the parameters that produced it."""
    rel_parts = path.relative_to(save_dir).parts
    if len(rel_parts) < 4:
        return None
    params = dict(zip((("iso3",), ("region",), ("result_type",)), rel_parts))

    metadata = None
    metadata_path = _metadata_path(path)
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except ValueError:
            LOGGER.warning(
                "Unreadable parameter record %s, using the file path instead",
                metadata_path,
            )

    if metadata is not None:
        tokens = None
        query = dict(metadata.get("query") or {})
        dates = query.pop("dates", None)
        params[("hazard_type",)] = metadata.get("hazard_type")
        for section, values in (
            ("ci", metadata.get("ci_params")),
            ("nw", metadata.get("network_params")),
            ("haz", query),
        ):
            values = _strip_volatile_fields(values, _PATH_IGNORED_KEYS)
            params.update(_flatten_params(values, (section,)))
        description = metadata.get("description")
        saved = metadata.get("saved_at") or _saved_date_from_result_path(path)
    else:
        tokens, path_params, dates, description = _params_from_path(rel_parts)
        params.update(path_params)
        saved = _saved_date_from_result_path(path)

    params[("date_start",)], params[("date_end",)] = _date_bounds(dates)
    params[("description",)] = description or None
    params[("saved",)] = pd.Timestamp(saved)
    params = {key: value for key, value in params.items() if value is not None}
    return {"path": path, "params": params, "tokens": tokens}


def _scan_runs(save_dir, iso3=None, region=_ANY, result_type=None):
    """Read all results saved in the result hierarchy below save_dir."""
    save_dir = Path(save_dir)
    pattern = "/".join(
        [
            "*" if iso3 is None else _slugify_path_part(iso3),
            "*" if region == _ANY else _region_to_path_part(region),
            "*" if result_type is None else _slugify_path_part(result_type),
            "**",
            "*",
        ]
    )
    runs = []
    for path in sorted(save_dir.glob(pattern)):
        if path.suffix in _RESULT_EXTS:
            run = _read_run(path, save_dir)
            if run is not None:
                runs.append(run)
    return runs


def _same_value(wanted, saved):
    """Compare a requested value with a saved one, treating 1 and 1.0 as equal."""
    if isinstance(wanted, list) and isinstance(saved, list):
        return len(wanted) == len(saved) and all(
            _same_value(w, s) for w, s in zip(wanted, saved)
        )
    if isinstance(wanted, bool) or isinstance(saved, bool):
        return type(wanted) is type(saved) and wanted == saved
    if isinstance(wanted, (int, float)) and isinstance(saved, (int, float)):
        return float(wanted) == float(saved)
    return wanted == saved


def _saved_value(params, key):
    """Value saved for a parameter; a dict of its sub-parameters if it is nested."""
    if key in params:
        return params[key]
    nested = {
        ".".join(saved_key[len(key) :]): value
        for saved_key, value in params.items()
        if saved_key[: len(key)] == key
    }
    return nested or _NOT_SET


def _run_mismatches(run, wanted):
    """List (parameter, requested, saved) for each requested parameter a run does not meet."""
    mismatches = []
    for key, value in wanted.items():
        from_path = run["tokens"] is not None and key[0] in run["tokens"]
        if key == ("target_date",):
            start = run["params"].get(("date_start",))
            end = run["params"].get(("date_end",))
            saved = f"{start} to {end}" if start else _NOT_SET
            same = bool(start) and start <= value <= end
        elif from_path:
            label = _label_from_path(run["tokens"][key[0]], key[1:])
            saved = _label_to_value(label)
            same = label == _value_to_label(value) or _same_value(value, saved)
        else:
            saved = _saved_value(run["params"], key)
            same = saved != _NOT_SET and _same_value(value, saved)
        if value is None:
            same = saved == _NOT_SET
        if not same:
            requested = _NOT_SET if value is None else value
            mismatches.append((".".join(key), requested, saved))
    return mismatches


def _show(value):
    return value if value == _NOT_SET else repr(value)


def _describe_closest_runs(runs, wanted, save_dir, limit=3):
    """Describe the saved runs closest to a request and what separates them from it."""
    groups = {}
    for run in runs:
        mismatches = _run_mismatches(run, wanted)
        groups.setdefault(repr(mismatches), (mismatches, []))[1].append(run)
    closest = sorted(groups.values(), key=lambda group: len(group[0]))[:limit]

    lines = []
    for mismatches, group in closest:
        lines.append(
            f"- {len(group)} saved run(s) differ in {len(mismatches)} parameter(s):"
        )
        lines.extend(
            f"    {name}: requested {_show(value)}, saved {_show(saved)}"
            for name, value, saved in mismatches
        )
        lines.append(f"    e.g. {group[-1]['path'].relative_to(save_dir)}")
    return "\n".join(lines)


def _differing_params(runs):
    """Parameters taking more than one value across runs, as {name: values}."""
    keys = {key for run in runs for key in run["params"]} - _BOOKKEEPING_KEYS
    differing = {}
    for key in sorted(keys):
        values = []
        for run in runs:
            value = run["params"].get(key, _NOT_SET)
            if value not in values:
                values.append(value)
        if len(values) > 1:
            differing[".".join(key)] = values
    return differing


def _describe_missing_results(save_dir, iso3, region, result_type):
    """Say where results were expected and what exists at the closest existing level."""
    wanted_dir = (
        Path(save_dir)
        / _slugify_path_part(iso3)
        / _region_to_path_part(region)
        / _slugify_path_part(result_type)
    )
    existing = wanted_dir
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    found = sorted(
        path.name
        for path in existing.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    return (
        f"No {result_type} results are saved in {wanted_dir}.\n"
        f"{existing} contains: {', '.join(found[:20]) or 'no folders'}"
    )


def save_resultdf(ci_network_disr, path_save, result_params=None, **kwargs):
    """Save detailed disrupted-network results in the path-based result hierarchy.

    The parameters in ``result_params`` are written to a JSON file next to the
    result. Returns the paths of the result and of its parameter record.
    """
    result_params = result_params or kwargs.get("metadata") or {}
    vars_to_keep_edges = ["ci_type", "func_internal", "func_tot", "imp_dir", "geometry"]
    vars_to_keep_nodes = vars_to_keep_edges.copy()
    vars_to_keep_nodes.extend(
        [
            colname
            for colname in ci_network_disr.nodes.columns
            if "actual_supply_" in colname
        ]
    )
    vars_to_keep_nodes.extend(["counts"])

    df_res = ci_network_disr.nodes[ci_network_disr.nodes.ci_type == "people"][
        vars_to_keep_nodes
    ]
    df_list = []
    for ci_type in ["healthcare", "education", "celltower", "power_plant"]:
        df_list.append(
            ci_network_disr.nodes[ci_network_disr.nodes.ci_type == ci_type][
                vars_to_keep_nodes
            ]
        )
    for ci_type in ["power_line", "road"]:
        df_list.append(
            ci_network_disr.edges[ci_network_disr.edges.ci_type == ci_type][
                vars_to_keep_edges
            ]
        )
    df_res = pd.concat([df_res] + df_list, axis=0)

    iso3 = result_params.get("iso3", "unknown")
    region = result_params.get("region")
    haz_params = {
        "event_name": result_params.get("event_name"),
        **(result_params.get("query") or {}),
    }
    result_dir = build_result_dir(
        path_save,
        country=iso3,
        region=region,
        result_type="network_results",
        ci_params=result_params.get("ci_params"),
        nw_params=result_params.get("network_params"),
        haz_type=result_params.get("hazard_type"),
        haz_params=haz_params,
    )
    filename, haz_param_dir = _make_result_filename(
        "network_results",
        haz_params=haz_params,
        ext=".feather",
        excluded_name_values=[iso3, region],
    )
    if haz_param_dir is not None:
        result_dir = result_dir / haz_param_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    filepath = result_dir / filename
    df_res.to_feather(filepath)
    metadata_path = _write_run_metadata(
        filepath,
        "network_results",
        iso3,
        region,
        result_params.get("hazard_type"),
        result_params.get("ci_params"),
        result_params.get("network_params"),
        haz_params,
    )
    return filepath, metadata_path


def save_result_aggregate(
    result,
    save_dir,
    iso3,
    query,
    network_params,
    ci_params,
    region=None,
    hazard_type="RF",
    description="",
    result_type=None,
):
    """Save a result in the path-based result hierarchy.

    A ``Network`` is written as a zip archive with ``Network.save_network_zip``
    (``result_type`` defaults to ``"network"``); load it back with
    ``Network.load_network_zip(path.parent, path.stem)``. Anything else, such
    as aggregate service stats, is pickled (``result_type`` defaults to
    ``"service_stats"``).

    The full parameter set (``iso3``, ``region``, ``hazard_type``, ``ci_params``,
    ``network_params`` and ``query``) is written to a JSON file next to the
    result; ``load_service_stats_by_parameters`` and ``list_runs`` read it to
    find the result again. Saving the same parameters twice on one day replaces
    the earlier result. Returns the paths of the result and of its parameter
    record.
    """
    is_network = hasattr(result, "save_network_zip")
    if result_type is None:
        result_type = "network" if is_network else "service_stats"

    result_dir = build_result_dir(
        save_dir,
        country=iso3,
        region=region,
        result_type=result_type,
        ci_params=ci_params,
        nw_params=network_params,
        haz_type=hazard_type,
        haz_params=query,
    )
    filename, haz_param_dir = _make_result_filename(
        result_type,
        haz_params=query,
        description=description,
        ext="" if is_network else ".pkl",
        excluded_name_values=[iso3, region],
    )
    if haz_param_dir is not None:
        result_dir = result_dir / haz_param_dir

    if is_network:
        filepath = result.save_network_zip(result_dir, filename)
    else:
        result_dir.mkdir(parents=True, exist_ok=True)
        filepath = result_dir / filename
        with open(filepath, "wb") as f:
            pickle.dump(result, f)
    metadata_path = _write_run_metadata(
        filepath,
        result_type,
        iso3,
        region,
        hazard_type,
        ci_params,
        network_params,
        query,
        description,
    )
    return filepath, metadata_path


def list_runs(
    save_dir=PATH_NW_RES,
    result_type="service_stats",
    iso3=None,
    region=_ANY,
    ci_params=None,
    network_params=None,
    hazard_type=None,
    query_subset=None,
    target_date=None,
    date_start=None,
    date_end=None,
):
    """List saved results and the parameters that produced them, one row per file.

    Every argument narrows the listing and none is required, so
    ``list_runs(iso3="SDN")`` shows everything saved for Sudan. Parameters are
    matched as in ``load_service_stats_by_parameters``. ``region=None`` selects
    whole-country runs; leave ``region`` out to list all regions.

    Returns
    -------
    pd.DataFrame
        One column per parameter (``ci.people.res``, ``nw.ppl_hc.dist``,
        ``haz.number``, ...) plus ``date_start``, ``date_end``, ``description``,
        ``saved`` and ``path``. ``has_metadata`` is False for results saved
        without a parameter record, whose parameters are read from their path.
    """
    wanted = _requested_params(
        ci_params,
        network_params,
        hazard_type,
        query_subset,
        target_date,
        date_start,
        date_end,
    )
    rows = []
    for run in _scan_runs(save_dir, iso3, region, result_type):
        if _run_mismatches(run, wanted):
            continue
        row = {".".join(key): value for key, value in run["params"].items()}
        row["has_metadata"] = run["tokens"] is None
        row["path"] = run["path"]
        rows.append(row)

    runs = pd.DataFrame(rows)
    first = ["iso3", "region", "result_type", "hazard_type", "date_start", "date_end"]
    last = ["description", "saved", "has_metadata", "path"]
    middle = sorted(set(runs.columns) - set(first) - set(last))
    columns = [col for col in first + middle + last if col in runs.columns]
    return runs[columns]


def _load_result(path):
    """Load a result file written by the save functions above."""
    path = Path(path)
    if path.suffix == ".zip":
        from climada_petals.engine.networks.nw_base import Network

        return Network.load_network_zip(path.parent, path.stem)
    if path.suffix == ".feather":
        return gpd.read_feather(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def load_service_stats_by_parameters(
    save_dir,
    iso3,
    region,
    network_params,
    result_type="service_stats",
    ci_params=None,
    hazard_type=None,
    query_subset=None,
    target_date=None,
    date_start=None,
    date_end=None,
    strict=True,
):
    """Find and load the result saved for a set of parameters.

    ``result_type`` selects what to load: ``"service_stats"`` (the default) or
    ``"network"`` for a network saved with ``save_result_aggregate``, which is
    returned as a ``Network``.

    Only the parameters given here are compared with the saved ones, so
    ``query_subset`` may list just the hazard parameters that identify the run.
    A value of None selects runs in which that parameter is not set.
    ``date_start`` and ``date_end`` are the first and last day of the saved
    ``query["dates"]``; ``target_date`` must lie between them.

    If the same parameters were saved several times, the most recent result is
    loaded. If nothing matches, or if the request matches runs with different
    parameters, an error names the parameters concerned. With ``strict=False``
    this is logged as a warning instead, returning no data or the most recent
    match. Use ``list_runs`` to see what is saved.

    Returns
    -------
    dict
        ``data`` and ``data_path`` hold the loaded result and its file (empty
        if nothing matched), ``params`` the parameters it was saved with and
        ``available`` all result files that were searched.
    """
    matches = {"data": [], "data_path": [], "params": [], "available": []}
    wanted = _requested_params(
        ci_params,
        network_params,
        hazard_type,
        query_subset,
        target_date,
        date_start,
        date_end,
    )
    runs = _scan_runs(save_dir, iso3, region, result_type)
    matches["available"] = [run["path"] for run in runs]
    matched = [run for run in runs if not _run_mismatches(run, wanted)]

    problem = None
    if not runs:
        problem = FileNotFoundError(
            _describe_missing_results(save_dir, iso3, region, result_type)
        )
    elif not matched:
        problem = FileNotFoundError(
            f"None of the {len(runs)} saved {result_type} runs for {iso3}, "
            f"{_region_to_path_part(region)} has the requested parameters. "
            f"Closest:\n{_describe_closest_runs(runs, wanted, save_dir)}"
        )
    else:
        differing = _differing_params(matched)
        if differing:
            listing = "\n".join(
                f"    {name}: {', '.join(str(v) for v in values[:8])}"
                + (f", ... ({len(values)} values)" if len(values) > 8 else "")
                for name, values in differing.items()
            )
            problem = ValueError(
                f"The request matches {len(matched)} saved {result_type} runs "
                f"with different parameters. They differ in:\n{listing}\n"
                f"Add these parameters to the request to select one run "
                f"(None selects {_NOT_SET})."
            )
    if problem is not None:
        if strict:
            raise problem
        LOGGER.warning("%s", problem)
        if not matched:
            return matches

    matched = sorted(
        matched,
        key=lambda run: (run["params"][("saved",)], run["path"].stat().st_mtime),
        reverse=True,
    )
    latest = matched[0]
    if len(matched) > 1:
        LOGGER.info(
            "Loading latest %s file %s. Older matching files are available: %s",
            result_type,
            latest["path"],
            [str(run["path"]) for run in matched[1:]],
        )

    matches["data"].append(_load_result(latest["path"]))
    matches["data_path"].append(latest["path"])
    matches["params"].append(
        {".".join(key): value for key, value in latest["params"].items()}
    )

    return matches
