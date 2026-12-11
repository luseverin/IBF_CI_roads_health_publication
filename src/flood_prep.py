import xarray as xr
import numpy as np
import pandas as pd
import gc
import warnings
from pathlib import Path
from climada_petals.hazard.rf_glofas.transform_ops import (
    save_file,
    download_glofas_discharge,
    reindex,
)
from climada_petals.hazard.rf_glofas import (
    RiverFloodInundation,
    hazard_series_from_dataset,
)
from climada_petals.hazard.rf_glofas.rf_glofas import DEFAULT_DATA_DIR
from climada.hazard.xarray import HazardXarrayReader
from climada.hazard.base import Hazard
from src.naming import make_haz_filename, make_date_name
from src.data import *

REQUIRED_DIMS = ["time", "latitude", "longitude"]
REQUIRED_DIMS_FORECAST = REQUIRED_DIMS + [
    "number",
    "step",
]
# dict gathering preprocessing functions
# quantile need to be taken directly on the entire dataset
pp_funcs = {
    "max_mem": lambda x: x.max(dim="number"),
    "mean_mem": lambda x: x.mean(dim="number", skipna=True),
    "max_step": lambda x: x.max(
        dim="step"
    ),  # "forecast_period" glofas3, "step" glofas4
    "qt_mem": lambda x, qt: x.quantile(dim="number", q=qt, skipna=True),
    "max_step_max_mem": lambda x: x.max(dim="step", skipna=True).max(
        dim="number", skipna=True
    ),
    "max_step_min_mem": lambda x: x.max(dim="step", skipna=True).min(
        dim="number", skipna=True
    ),
    "max_step_mean_mem": lambda x: x.max(dim="step", skipna=True).mean(
        dim="number", skipna=True
    ),
    "max_step_qt_mem": lambda x, qt: x.max(dim="step", skipna=True).quantile(
        dim="number", q=qt, skipna=True
    ),
    "cummax_time": lambda x: x.cumulative(dim="time").max(),
}


def harmonize_time_dim(ds_flood):
    """Harmonize the time dimension of the dataset."""
    if "valid_time" in ds_flood.dims:
        ds_flood = ds_flood.squeeze({"time": "valid_time"})
        ds_flood = ds_flood.rename_vars({"valid_time": "time"})
        ds_flood = ds_flood.swap_dims({"valid_time": "time"})
        ds_flood = ds_flood.squeeze({"valid_time": "time"})
        return ds_flood


def mask_degenerate_gumbel_cells(r_period, gumbel_fits, min_loc=1.0):
    """Set the return period to NaN in GloFAS cells with a near-zero Gumbel fit.

    Off-channel cells in arid regions have a discharge climatology close to zero, so
    their Gumbel fit is degenerate (loc and scale of order 0.01 m3/s). A tiny local
    discharge then maps to the maximum return period while the neighbouring cell gets
    RP~1, and bilinear regridding turns this checkerboard into GloFAS-cell-sized
    blocks in the flood maps. Masking these cells makes the regridder fill the flood
    plain from the nearest unmasked (river) cell instead.

    Parameters
    ----------
    r_period : xr.DataArray
        Return period on the GloFAS grid (latitude, longitude, ...).
    gumbel_fits : xr.Dataset
        Gumbel fit parameters with a ``loc`` variable, e.g.
        ``RiverFloodInundation.gumbel_fits``.
    min_loc : float
        Minimum Gumbel location parameter (m3/s) for a cell to be kept.

    Returns
    -------
    xr.DataArray
        ``r_period`` with masked cells set to NaN.
    """
    loc = reindex(gumbel_fits["loc"], r_period, tolerance=1e-3)
    keep = loc >= min_loc
    if not bool(keep.any()):
        raise ValueError(
            f"No GloFAS cell in the domain has a Gumbel loc >= {min_loc} m3/s; "
            "lower 'min_loc' or enlarge the region buffer."
        )
    return r_period.where(keep)


def _ensure_dims(ds, required_dims):
    """Ensure that the dataset has the required dimensions."""
    for dim in required_dims:
        if dim not in ds.dims:
            ds = ds.expand_dims(dim)
    return ds


def make_flood_data_g4(
    query,
    save=False,
    load=True,
    data_dir_rf_glofas=DEFAULT_DATA_DIR,
    data_dir_out=DATA_HAZ_FOR,
):
    """Wrapper function to load process and save flood data. Allows either analysis
    or forecast."""
    query_dict = query.copy()  # do not touch original dict to keep track
    # make forecast savename
    forecast_savename = make_haz_filename(**query_dict, suffixe=".nc")

    # pop args
    region = query_dict.pop("region", None)
    number = query_dict.pop("number", None)
    leadtime_split = query_dict.pop("leadtime_split", False)
    lead_time_days = query_dict.pop("lead_time_days", None)
    ppfuncname = query_dict.pop("preproc", None)
    ppfunc_args = query_dict.pop("pp_kwargs", None)
    num_proc = query_dict.pop("num_proc", None)
    postproc = query_dict.pop("postproc", None)

    rf = RiverFloodInundation(
        data_dir=data_dir_rf_glofas,
        store_intermediates=True,
    )
    # rf.clear_cache() #clear cache in case previous computation was interrupted
    # check if file exists
    if not load or not os.path.exists(
        os.path.join(data_dir_out, f"{forecast_savename}")
    ):
        print(f"Creating file {forecast_savename}...")
        if lead_time_days:
            # convert lead time to hour
            leadtime_hour = list(
                map(str, (np.arange(1, lead_time_days + 1, dtype=np.int_) * 24).flat)
            )
            if leadtime_split:
                # download forecast splitting by lead time
                dates = query_dict.pop("dates")
                forecast_ds = xr.concat(
                    [
                        download_glofas_discharge(
                            dates=pd.DatetimeIndex([date]),
                            leadtime_hour=lt_h,
                            num_proc=num_proc,
                            **query_dict,
                        )
                        for date, lt_h in zip(dates, leadtime_hour)
                    ],
                    dim="time",
                )

            else:
                # download forecast for each lead time
                query_dict["leadtime_hour"] = leadtime_hour
                forecast_ds = download_glofas_discharge(num_proc=num_proc, **query_dict)
        else:
            forecast_ds = download_glofas_discharge(num_proc=num_proc, **query_dict)

        # sort by time as dates are not ordered due to how dates are required
        forecast_ds = forecast_ds.sortby("time")

        # ensure required dims are present
        required_dims = (
            REQUIRED_DIMS_FORECAST if query["product"] == "forecast" else REQUIRED_DIMS
        )
        forecast_ds = _ensure_dims(forecast_ds, required_dims=required_dims)

        # pre processing
        if number is not None:
            forecast_ds = forecast_ds.sel(number=number)

        if ppfuncname:
            pp_func = pp_funcs.get(ppfuncname, None)
            if pp_func is None:
                raise ValueError(f"Preprocessing function {ppfuncname} not found.")
            forecast_ds = (
                pp_func(forecast_ds)
                if ppfunc_args is None
                else pp_func(forecast_ds, **ppfunc_args)
            )

        # compute
        ds_flood = rf.compute(
            discharge=forecast_ds,
            regrid_kws={"reuse_regridder": True},
        )

        if save:
            # save flood data
            try:
                save_file(ds_flood, data_dir_out / forecast_savename, zlib=False)
            except PermissionError:
                Path(data_dir_out / forecast_savename).unlink()
                save_file(ds_flood, data_dir_out / forecast_savename)
            # re-open from stable path to avoid temp cache dependencies
            ds_flood = xr.open_dataset(data_dir_out / forecast_savename, chunks="auto")
        else:
            # materialize data before RiverFloodInundation temp cache is cleaned up
            ds_flood = ds_flood.load()
        # ensure files and data are properly closed and deleted
        forecast_ds.close()
        # del rf
        gc.collect()

    else:
        print(f"File {forecast_savename} already exists: loading file.")
        ds_flood = xr.open_dataset(data_dir_out / (forecast_savename), chunks="auto")

    # crop to region
    if region is not None:
        ds_flood = ds_flood.sortby("latitude")
        ds_flood = ds_flood.sel(
            latitude=slice(region[1], region[3]), longitude=slice(region[0], region[2])
        )

    if postproc:
        postproc_func = pp_funcs.get(postproc, None)
        if postproc_func is None:
            raise ValueError(f"Postprocessing function {postproc} not found.")
        ds_flood = postproc_func(ds_flood) if postproc_func is not None else ds_flood

    return ds_flood


def crop_to_bbox(da, bbox, buffer=0.0):
    """Crop to [lon_min, lat_min, lon_max, lat_max]; works with either latitude order."""
    lon_min, lat_min, lon_max, lat_max = bbox
    lat_min, lat_max = lat_min - buffer, lat_max + buffer
    lat = (
        slice(lat_max, lat_min)
        if da.latitude[0] > da.latitude[-1]
        else slice(lat_min, lat_max)
    )
    return da.sel(latitude=lat, longitude=slice(lon_min - buffer, lon_max + buffer))


def process_flood_data(
    forecast_ds,
    query,
    savename,
    region=None,
    buffer=0.1,
    coarsening=None,
    min_gumbel_loc=1.0,
    number=None,
    ppfuncname=None,
    ppfunc_args=None,
    postproc=None,
    save=False,
    data_dir_out=DATA_HAZ_FOR,
    return_rp_regrid=False,
    fix_none_loc_gumbel=False,
):
    """Compute flood depth from downloaded GloFAS discharge for an optional sub-region.

    Runs the steps of ``RiverFloodInundation.compute`` one by one so that the flood
    maps can be cropped to ``region`` and GloFAS cells with a degenerate Gumbel fit can
    be masked before regridding (see :func:`mask_degenerate_gumbel_cells`). Set
    ``min_gumbel_loc=None`` to skip the masking.

    With ``return_rp_regrid=True`` the return period regridded onto the flood map grid
    (after masking) is returned as well: ``(ds_flood, rp_regrid)``. It is copied out of
    the temporary cache before that is deleted, to ``<savename stem>_rp_regrid.nc`` in
    ``data_dir_out`` if ``save`` is true, otherwise into memory.
    """
    rf = RiverFloodInundation(store_intermediates=True)  # fresh: no stale regridder

    forecast_ds = forecast_ds.sortby("time")
    required_dims = (
        REQUIRED_DIMS_FORECAST if query["product"] == "forecast" else REQUIRED_DIMS
    )
    forecast_ds = _ensure_dims(forecast_ds, required_dims=required_dims)

    # crop discharge with a buffer so bilinear regridding at the edges has support
    if region is not None:
        forecast_ds = crop_to_bbox(forecast_ds, region, buffer=buffer)

    if number is not None:
        forecast_ds = forecast_ds.sel(number=number)
    if ppfuncname:
        pp_func = pp_funcs.get(ppfuncname)
        if pp_func is None:
            raise ValueError(f"Preprocessing function {ppfuncname} not found.")
        forecast_ds = (
            pp_func(forecast_ds)
            if ppfunc_args is None
            else pp_func(forecast_ds, **ppfunc_args)
        )

    # same steps as rf.compute, but with cropped flood maps and masked return period
    rf.return_period(discharge=forecast_ds)  # written to the cache
    r_period = xr.open_dataarray(
        rf.cache_paths.return_period, chunks={"latitude": -1, "longitude": -1}
    )
    if min_gumbel_loc is not None and fix_none_loc_gumbel:
        r_period = mask_degenerate_gumbel_cells(
            r_period, rf.gumbel_fits, min_loc=min_gumbel_loc
        )
    flood_maps = rf.load_flood_maps(reference=forecast_ds, coarsening=coarsening)
    if region is not None:
        flood_maps = crop_to_bbox(flood_maps, region)
    rf.regrid(r_period=r_period, flood_maps=flood_maps)
    r_period.close()

    ds_flood = xr.Dataset()
    ds_flood["flood_depth"] = rf.flood_depth(flood_maps=flood_maps)
    rf.apply_protection()
    ds_flood["flood_depth_flopros"] = rf.flood_depth(flood_maps=flood_maps)

    if save:
        outpath = data_dir_out / savename
        if outpath.exists():
            outpath.unlink()
        save_file(ds_flood, outpath, zlib=True, complevel=4)
        ds_flood = xr.open_dataset(outpath, chunks="auto")
    else:
        ds_flood = ds_flood.load()  # materialise before rf's temp cache is removed

    # copy the regridded return period out of the cache before it is deleted
    rp_regrid = None
    if return_rp_regrid:
        rp_cached = xr.open_dataarray(
            rf.cache_paths.return_period_regrid, chunks="auto"
        )
        if save:
            if fix_none_loc_gumbel:
                savename += "_fixed_gumbel"
            rp_path = data_dir_out / f"{Path(savename).stem}_rp_regrid.nc"
            if rp_path.exists():
                rp_path.unlink()
            save_file(rp_cached, rp_path, zlib=True, complevel=4)
            rp_regrid = xr.open_dataarray(rp_path, chunks="auto")
        else:
            rp_regrid = rp_cached.load()
        rp_cached.close()

    forecast_ds.close()
    del rf
    gc.collect()

    if postproc:
        postproc_func = pp_funcs.get(postproc)
        if postproc_func is None:
            raise ValueError(f"Postprocessing function {postproc} not found.")
        ds_flood = postproc_func(ds_flood)
    if return_rp_regrid:
        return ds_flood, rp_regrid
    return ds_flood


def find_flood_files(query, region_name, suffix="native", data_dir=DATA_HAZ_FOR):
    """Find the flood files that ``process_flood_data`` wrote for ``query``.

    The chunked loop in ``prepare_glofas_flood_data.ipynb`` saves one file per chunk
    of dates, named ``make_haz_filename(<chunk query>) + f"_{region_name}_{suffix}.nc"``.
    The date part of those names is matched with a wildcard, and only the files whose
    date range overlaps ``query["dates"]`` are kept. ``*_rp_regrid.nc`` files do not
    match the pattern.

    ``query["number"]`` is part of the name only for files processed per member
    (``..._mem<n>_...``). If no such file exists, files holding all members are
    returned instead; ``load_flood_files`` then selects the member.

    Returns a list of ``(first date, last date, path)`` tuples sorted by first date.
    """
    files = _find_flood_files(query, region_name, suffix, data_dir)
    if not files and query.get("number") is not None:
        files = _find_flood_files(
            {k: v for k, v in query.items() if k != "number"}, region_name, suffix, data_dir
        )
    return files


def _find_flood_files(query, region_name, suffix, data_dir):
    dates = pd.DatetimeIndex(query["dates"])
    full_name = make_haz_filename(**{**query, "dates": dates}, suffixe="").rstrip("_")
    date_str = make_date_name(dates)
    head, tail = full_name.split(date_str, 1)
    end = f"{tail}_{region_name}_{suffix}.nc"

    files = []
    for path in Path(data_dir).glob(f"{head}*{end}"):
        date_part = path.name[len(head) : -len(end)]
        try:
            first, last = pd.Timestamp(date_part[:10]), pd.Timestamp(date_part[-10:])
        except ValueError:
            continue  # wildcard matched something that is not a date range
        if last >= dates.min() and first <= dates.max():
            files.append((first, last, path))
    return sorted(files)


def load_flood_files(
    query, region_name, suffix="native", data_dir=DATA_HAZ_FOR, variables=None
):
    """Open the chunked flood files for ``query`` lazily as one dataset along time.

    A single file covering all of ``query["dates"]`` (e.g. a concatenated export) is
    used on its own if present; otherwise all overlapping chunk files are combined.
    Dates are sorted, duplicates dropped and the result is restricted to
    ``query["dates"]``; dates without data trigger a warning. If the files hold
    ensemble members, ``query["number"]`` (if set) selects one or several of them.
    """
    files = find_flood_files(query, region_name, suffix=suffix, data_dir=data_dir)
    dates = pd.DatetimeIndex(query["dates"])
    if not files:
        raise FileNotFoundError(
            f"No flood files for region '{region_name}' ({suffix}) between "
            f"{dates.min().date()} and {dates.max().date()} in {data_dir}"
        )
    covering = [p for first, last, p in files if first <= dates.min() and last >= dates.max()]
    paths = covering[:1] if covering else [p for _, _, p in files]

    parts = [xr.open_dataset(p, chunks={}, decode_timedelta=False) for p in paths]
    if variables is not None:
        parts = [ds[list(variables)] for ds in parts]
    ds = xr.concat(
        parts, dim="time", data_vars="minimal", coords="minimal", compat="override"
    )
    ds = ds.sortby("time")
    ds = ds.isel(time=~ds.indexes["time"].duplicated())
    if "number" in ds.dims and query.get("number") is not None:
        ds = ds.sel(number=query["number"])

    missing = dates.difference(ds.indexes["time"])
    if len(missing):
        warnings.warn(
            f"{len(missing)} of {len(dates)} dates have no flood data for "
            f"'{region_name}': {', '.join(str(d.date()) for d in missing[:5])}"
            + (" ..." if len(missing) > 5 else "")
        )
    return ds.sel(time=ds.indexes["time"].intersection(dates))


def flood_hazard_from_files(
    query,
    region_name,
    intensity="flood_depth",
    time_agg="max",
    suffix="native",
    data_dir=DATA_HAZ_FOR,
    haz_type="RF",
    return_flood=False,
):
    """Build a CLIMADA ``Hazard`` from the chunked flood files of ``query``.

    Parameters
    ----------
    query : dict
        Hazard query as used for ``process_flood_data`` (product, countries, dates,
        lead_time_days, preproc, pp_kwargs, ...). Extra keys are ignored.
    region_name : str
        Region label used in the file names, e.g. ``"Jubaland"``.
    intensity : str
        ``"flood_depth"`` or ``"flood_depth_flopros"``.
    time_agg : str or None
        Reduction over the dates, e.g. ``"max"``, giving a single event dated on the
        first date of the period. ``None`` keeps one event per date.

    return_flood : bool
        Also return the flood field the hazard was built from, as a DataArray with
        one time step per event (e.g. for maps).

    Files that hold all ensemble members (e.g. Sudan runs without member
    reduction) need ``query["number"]`` to pick one member per hazard.
    """
    ds = load_flood_files(
        query, region_name, suffix=suffix, data_dir=data_dir, variables=[intensity]
    )
    if "number" in ds.dims:
        raise ValueError(
            f"The flood files for '{region_name}' hold {ds.sizes['number']} ensemble "
            "members; set query['number'] to one member, or pass numbers=[...] to "
            "run_simulations_from_files to run several."
        )
    if time_agg is not None:
        first_date = ds.indexes["time"].min()
        agg = getattr(ds[intensity], time_agg)(dim="time", skipna=True)
        ds = agg.expand_dims(time=[first_date]).to_dataset(name=intensity)
    ds = ds.drop_vars(
        [c for c in ("quantile", "step", "surface", "valid_time") if c in ds.coords]
    )
    ds = ds.transpose("time", "latitude", "longitude").load()

    haz = Hazard.from_xarray_raster(
        ds,
        hazard_type=haz_type,
        intensity=intensity,
        intensity_unit="m",
        coordinate_vars={"event": "time"},
        data_vars={"date": "time"},
        rechunk=False,
    )
    if return_flood:
        return haz, ds[intensity]
    return haz


def make_flood_data(query_dict, save=False, load=True):
    """Wrapper function to load process and save flood data. Allows either analysis
    or forecast."""

    # make forecast savename
    forecast_savename = make_haz_filename(
        query_dict, query_dict["quantile"], suffixe=".nc"
    )

    # check if file exists
    if load and os.path.exists(os.path.join(DATA_HAZ_FOR, f"{forecast_savename}")):
        print(f"File {forecast_savename} already exists: loading file.")
        ds_flood = xr.open_dataset(DATA_HAZ_FOR / (forecast_savename))
        file_exists = True
    else:
        file_exists = False
        rf = RiverFloodInundation()
        if query_dict["product"] == "forecast":
            # convert lead time to hour
            leadtime_hour = list(
                map(
                    str,
                    (
                        np.arange(1, query_dict["lead_time_days"] + 1, dtype=np.int_)
                        * 24
                    ).flat,
                )
            )
            # check number of days queried
            if isinstance(query_dict["dates"], pd.Timestamp):
                date_from = pd.Timestamp(query_dict["dates"]).date().isoformat()
                date_to = None
            else:
                date_from = pd.Timestamp(query_dict["dates"].min()).date().isoformat()
                date_to = pd.Timestamp(query_dict["dates"].max()).date().isoformat()
            # download forecast
            forecast_ds = download_glofas_discharge(
                product="forecast",
                date_from=date_from,
                date_to=date_to,
                countries=query_dict["countries"],
                preprocess=pp_funcs[query_dict["preproc"]],
                leadtime_hour=leadtime_hour,
                num_proc=8,
                system_version="version_3_1",
                # format="netcdf"
            )
            ds_flood = rf.compute(discharge=forecast_ds)
        else:
            # download reanalysis
            years = np.unique(query_dict["dates"].year)
            rf.download_reanalysis(
                countries=query_dict["countries"],
                year=years[0],  # currently can only download one year at a time
                num_proc=8,
                # preprocess=lambda x : x.sel(time=x.time.dt.year.isin(years)),
                system_version="version_3_1",  # "version_3_1", "operational"  # Version mislabeled
                # format="netcdf"
            )
            ds_flood = rf.compute()

        # harmonize time dimension
        # ds_flood = harmonize_time_dim(ds_flood)
        # select date for reanalysis
        if not query_dict["product"] == "forecast":
            daymin = np.max([ds_flood.time.min(), query_dict["forecast_date"].min()])
            daymax = np.min([ds_flood.time.max(), query_dict["forecast_date"].max()])
            # raise error if data not available
            if daymin > daymax:
                raise ValueError(
                    f"Max day available for reanalysis {daymax} is smaller than min queried day {daymin}."
                )
            time_idx = pd.date_range(daymin, daymax)
            ds_flood = ds_flood.sel(time=ds_flood.time.isin(time_idx), method="nearest")

        if query_dict[
            "quantile"
        ]:  # dask does not allow taking quantiles during preproc, need to do it postproc
            ds_flood = ds_flood.quantile(query_dict["quantile"], dim="number")

    # crop to region
    if query_dict["region"]:
        ds_flood = ds_flood.sortby("latitude")
        ds_flood = ds_flood.sel(
            latitude=slice(query_dict["region"][1], query_dict["region"][3]),
            longitude=slice(query_dict["region"][0], query_dict["region"][2]),
        )

    if save:
        if query_dict["region"]:
            print("Avoid saving for regional extent, skipping save...")
        else:
            if file_exists:
                print(f"Rewriting file {forecast_savename}...")
            try:
                save_file(ds_flood, DATA_HAZ_FOR / forecast_savename)
            except PermissionError:
                Path(DATA_HAZ_FOR / forecast_savename).unlink()
                save_file(ds_flood, DATA_HAZ_FOR / forecast_savename)

    # make haz file
    haz = hazard_series_from_dataset(
        ds_flood, intensity="flood_depth", event_dim="time"
    )
    # if isinstance(haz, pd.Series):
    #    #in case haz comes back as series
    #    haz = haz[0]

    return haz, ds_flood


def flood_from_xarray(flood_ds, coordinate_vars, intensity_var, crs, haz_type="RF"):
    """Parse flood data from xarray dataset to climada hazard object.
    Args:
        flood_ds (xarray dataset): flood data
        coordinate_vars (dict): dictionary mapping coordinate variable names to "latitude" and "longitude"
        intensity_var (str): name of the variable containing the flood intensity
        crs (str): coordinate reference system of the input data
    Returns:        haz (Hazard): climada hazard object containing the flood data
    """
    # need to add dummy time dimension if not already there
    if "time" not in flood_ds.dims:
        flood_ds = flood_ds.expand_dims("time")

    haz_reader = HazardXarrayReader(
        flood_ds, coordinate_vars=coordinate_vars, intensity=intensity_var, crs=crs
    )
    haz_kwargs = haz_reader.get_hazard_kwargs()
    if haz_type is not None:
        haz_kwargs["haz_type"] = haz_type
    haz = Hazard(**haz_kwargs)
    return haz


def _extract_time_from_cima_filename(path):
    """Parse timestamp like YYYYMMDDHHMM from CIMA flood file names."""
    name = str(path)
    stem = name.rsplit(".", 1)[0]
    ts = stem[-12:]
    return pd.to_datetime(ts, format="%Y%m%d%H%M")


def read_cima_flood_data_xr(
    path_data_cima,
    region,
    start_date=None,
    end_date=None,
    cycle="0000",
    chunks=None,
    target_crs=None,
    parallel=False,
    max_files=None,
    file_glob="flood_hazard_map_floodproofs_IGAD_{region}_*.tif",
):
    """Load one or many CIMA flood GeoTIFFs as a single xarray.Dataset.

    Notes
    -----
    - Keep ``target_crs=None`` for the initial load to avoid expensive immediate reprojection.
    - Reproject only after selecting a subset (e.g., one time step).
    """
    pattern = f"**/{cycle}/" + file_glob.format(region=region)
    files = sorted(path_data_cima.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No CIMA flood files found with pattern: {pattern}")

    # Optional date filtering before opening files.
    if start_date is not None or end_date is not None:
        times_all = pd.DatetimeIndex(
            [_extract_time_from_cima_filename(f) for f in files]
        )
        start_ts = (
            pd.to_datetime(start_date) if start_date is not None else times_all.min()
        )
        end_ts = pd.to_datetime(end_date) if end_date is not None else times_all.max()
        keep = (times_all >= start_ts) & (times_all <= end_ts)
        files = [f for f, k in zip(files, keep) if k]

    if not files:
        raise FileNotFoundError("No CIMA flood files left after date filtering.")

    if max_files is not None:
        files = files[: int(max_files)]

    def _preprocess(ds):
        if "band" in ds.dims:
            ds = ds.isel(band=0, drop=True)
        first_var = list(ds.data_vars)[0]
        ds = ds.rename({first_var: "flood_depth"})
        return ds

    ds = xr.open_mfdataset(
        [str(f) for f in files],
        engine="rasterio",
        combine="nested",
        concat_dim="time",
        preprocess=_preprocess,
        chunks=chunks,
        parallel=parallel,
    )
    times = pd.DatetimeIndex([_extract_time_from_cima_filename(f) for f in files])
    ds = ds.assign_coords(time=("time", times)).sortby("time")
    ds = ds.rename({"x": "longitude", "y": "latitude"})

    if target_crs is not None:
        ds = ds.rio.reproject(target_crs)

    return ds
