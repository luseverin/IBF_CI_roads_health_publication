### Functions for calculating network impacts

import copy as cp

import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.data import *
from src.naming import *
from src.utils import *
from src.flood_prep import (
    make_flood_data_g4,
    flood_hazard_from_files,
    load_flood_files,
)
from climada.hazard.base import Hazard
from climada_petals.engine.networks import nw_utils as nwu
from climada_petals.engine.networks.nw_calcs import NetworkCalcs
from climada_petals.engine.networks.nw_impacts import (
    exposure_from_edges,
    exposure_from_nodes,
)
from climada_petals.engine.networks.nw_impacts import NetworkImpactCalc


def process_member(
    key,
    number,
    network_init,
    network_params,
    impf_set,
    thresh_func_dict,
    df_dependencies,
    friction_surf,
    region,
    query,
    savename_nw,
    iso3,
    haz_type,
    ci_params,
    load,
    data_dir_out=DATA_HAZ_FOR,
):
    """Process one ensemble member sequentially."""

    # Open only this member
    iquery = cp.deepcopy(query)
    iquery[key] = number
    ds = make_flood_data_g4(iquery, data_dir_out=data_dir_out, save=True, load=True)

    haz = Hazard.from_xarray_raster(
        ds,
        hazard_type=haz_type,
        intensity="flood_depth",
        intensity_unit="m",
        coordinate_vars={"event": "time"},
        data_vars={"date": "time"},
        rechunk=False,
    )

    service_dict = {}

    for eid, event_name in zip(haz.event_id, haz.event_name):

        service_dict[event_name] = wrapper_impacts_cascades_saving(
            haz.select(event_id=[eid]),
            network_init,
            network_params,
            impf_set,
            thresh_func_dict,
            df_dependencies,
            friction_surf,
            region,
            iquery,
            savename_nw,
            iso3,
            haz_type,
            ci_params,
            "multi-hazard test",
            load,
        )

    save_result_aggregate(
        result=service_dict,
        save_dir=PATH_NW_RES,
        iso3=iso3,
        query=iquery,
        network_params=network_params,
        ci_params=ci_params,
        region=region,
        hazard_type=haz_type,
        description=f"impact timeseries {iso3}",
    )


def run_wrapper(args):
    return wrapper_impacts_cascades_saving(*args)


def process_member_parallel_events(
    key,
    value,
    network_init,
    network_params,
    impf_set,
    thresh_func_dict,
    df_dependencies,
    friction_surf,
    region,
    query,
    savename_nw,
    iso3,
    haz_type,
    ci_params,
    load,
    max_workers,
    data_dir_out=DATA_HAZ_FOR,
):
    iquery = cp.deepcopy(query)
    if key is not None:
        iquery[key] = value
    ds = make_flood_data_g4(iquery, data_dir_out=data_dir_out, save=True, load=True)

    haz = Hazard.from_xarray_raster(
        ds,
        hazard_type=haz_type,
        intensity="flood_depth",
        intensity_unit="m",
        coordinate_vars={"event": "time"},
        data_vars={"date": "time"},
        rechunk=False,
    )

    _run_events_and_save(
        haz,
        iquery,
        max_workers,
        network_init,
        network_params,
        impf_set,
        thresh_func_dict,
        df_dependencies,
        friction_surf,
        region,
        savename_nw,
        iso3,
        haz_type,
        ci_params,
        load,
    )


def _run_events_and_save(
    haz,
    iquery,
    max_workers,
    network_init,
    network_params,
    impf_set,
    thresh_func_dict,
    df_dependencies,
    friction_surf,
    region,
    savename_nw,
    iso3,
    haz_type,
    ci_params,
    load,
    save_network=False,
):
    """Run impacts and cascades for every event of ``haz`` and save the aggregate.

    Events run in a process pool of ``max_workers``; with a single event or
    ``max_workers <= 1`` they run in this process, which avoids pickling large
    (e.g. native-resolution) hazards into worker processes. With
    ``save_network`` the disrupted, cascaded network of each event is saved too
    (see ``wrapper_impacts_cascades_saving``).
    """
    args = []

    for eid in haz.event_id:
        args.append(
            (
                haz.select(event_id=[eid]),
                network_init,
                network_params,
                impf_set,
                thresh_func_dict,
                df_dependencies,
                friction_surf,
                region,
                iquery,
                savename_nw,
                iso3,
                haz_type,
                ci_params,
                "multi-hazard test",
                load,
                save_network,
            )
        )

    if max_workers is None or max_workers <= 1 or len(args) == 1:
        results = [run_wrapper(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(run_wrapper, args))

    service_dict = dict(zip(haz.event_name, results))

    save_result_aggregate(
        result=service_dict,
        save_dir=PATH_NW_RES,
        iso3=iso3,
        query=iquery,
        network_params=network_params,
        ci_params=ci_params,
        region=region,
        hazard_type=haz_type,
        description=f"impact timeseries {iso3}",
    )


def native_run_query(query, intensity="flood_depth", time_agg="max", suffix="native"):
    """Query under which ``run_simulations_from_files`` saves its results.

    Adds ``time_agg``, ``resolution`` and (if not ``"flood_depth"``) ``intensity`` to
    ``query``, so these runs are told apart from per-date runs of the same query.
    """
    run_query = cp.deepcopy(query)
    run_query["time_agg"] = time_agg
    run_query["resolution"] = suffix
    if intensity != "flood_depth":
        run_query["intensity"] = intensity
    return run_query


def run_simulations_from_files(
    region_name,
    query,
    intensity="flood_depth",
    time_agg="max",
    suffix="native",
    max_workers=1,
    data_dir=DATA_HAZ_FOR,
    save_network=True,
    numbers=None,
    **kwargs,
):
    """Run impacts and cascades on flood files written by ``process_flood_data``.

    Loads the chunked files for ``query`` and ``region_name`` (see
    ``flood_hazard_from_files``) instead of computing the hazard with
    ``make_flood_data_g4``. With ``time_agg="max"`` (default) the flood depth is
    reduced to its maximum over all dates, giving one event per region; with
    ``time_agg=None`` every date is an event.

    Results are saved under ``native_run_query(query, ...)``, so they do not
    overwrite the per-date results of other runs. With ``save_network`` (default)
    the disrupted, cascaded network of each event is saved as well; load it with
    ``load_native_run`` (e.g. in ``forecast_maps.ipynb``). Remaining keyword
    arguments are those of ``SimulationConfig`` (``network_init``,
    ``network_params``, ``impf_set``, ...).

    If the files hold all ensemble members, choose them with ``query["number"]``
    (one member) or ``numbers`` (several members, each a separate run saved with
    its ``number``). With ``numbers``, ``max_workers`` members run in parallel
    processes and the events of each member run one after another; otherwise
    ``max_workers`` parallelises the events.

    Returns the hazard that was used, or None when running ``numbers``.
    """
    if numbers is not None:
        member_kwargs = dict(
            region_name=region_name,
            intensity=intensity,
            time_agg=time_agg,
            suffix=suffix,
            max_workers=1,
            data_dir=data_dir,
            save_network=save_network,
            **kwargs,
        )
        queries = {n: {**query, "number": n} for n in numbers}
        if max_workers is None or max_workers <= 1 or len(queries) == 1:
            for n, q in queries.items():
                run_simulations_from_files(query=q, **member_kwargs)
                print(f"Finished number: {n}")
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futures = {
                    ex.submit(run_simulations_from_files, query=q, **member_kwargs): n
                    for n, q in queries.items()
                }
                for future in as_completed(futures):
                    n = futures[future]
                    try:
                        future.result()
                        print(f"Finished number: {n}")
                    except Exception as e:
                        print(f"number {n} failed: {e}")
        return None

    iquery = native_run_query(query, intensity, time_agg, suffix)

    haz = flood_hazard_from_files(
        query,
        region_name,
        intensity=intensity,
        time_agg=time_agg,
        suffix=suffix,
        data_dir=data_dir,
        haz_type=kwargs.get("haz_type", "RF"),
    )
    _run_events_and_save(haz, iquery, max_workers, save_network=save_network, **kwargs)
    return haz


def load_native_run(
    region_name,
    query,
    iso3,
    region,
    ci_params,
    network_params,
    intensity="flood_depth",
    time_agg="max",
    suffix="native",
    event_date=None,
    haz_type="RF",
    save_dir=PATH_NW_RES,
    data_dir=DATA_HAZ_FOR,
):
    """Load the network and flood field of a ``run_simulations_from_files`` run.

    Parameters
    ----------
    region_name : str
        Region label of the flood files, e.g. ``"Jubaland"``.
    query : dict
        The hazard query passed to ``run_simulations_from_files``.
    region : str or list
        Region as saved with the results, e.g. ``region_name_map["Jubaland"]``.
    ci_params, network_params : dict
        Must equal those of the run.
    event_date : str or None
        Event to load; defaults to the first date of ``query["dates"]``, which is
        the date of the single event of a ``time_agg`` run.

    Returns
    -------
    network : Network
        Disrupted, cascaded network of the event.
    flood : xarray.DataArray
        Flood field the impacts were computed on (``time_agg`` over the dates, or
        the event date if ``time_agg`` is None).
    path : Path
        File the network was loaded from.
    """
    dates = pd.DatetimeIndex(query["dates"])
    if event_date is None:
        event_date = dates.min()
    event_date = pd.Timestamp(event_date).strftime("%Y-%m-%d")

    run_query = native_run_query(query, intensity, time_agg, suffix)
    query_subset = {
        k: v for k, v in run_query.items() if k not in ("dates", "countries", "region")
    }
    query_subset["event_date"] = event_date
    res = load_service_stats_by_parameters(
        save_dir=save_dir,
        iso3=iso3,
        region=region,
        network_params=network_params,
        ci_params=ci_params,
        result_type="network",
        hazard_type=haz_type,
        query_subset=query_subset,
        date_start=dates.min().strftime("%Y-%m-%d"),
        date_end=dates.max().strftime("%Y-%m-%d"),
    )

    ds = load_flood_files(
        query, region_name, suffix=suffix, data_dir=data_dir, variables=[intensity]
    )[intensity]
    if time_agg is not None:
        flood = getattr(ds, time_agg)(dim="time", skipna=True)
    else:
        flood = ds.sel(time=event_date)
    flood = flood.drop_vars(
        [c for c in ("quantile", "step", "surface", "valid_time") if c in flood.coords]
    )
    return res["data"][0], flood, res["data_path"][0]


def run_simulations(
    key,
    values,
    parallel_axis="number",
    max_workers=4,
    data_dir_out=DATA_HAZ_FOR,
    **kwargs,
):
    """
    Parameters
    ----------
    ensemble_members : list
    parallel_axis : {"number", "event"}
    """
    if key is None:  # run events parallel
        process_member_parallel_events(
            key,
            value=None,
            data_dir_out=data_dir_out,
            max_workers=max_workers,
            **kwargs,
        )
    else:
        if parallel_axis == "number":

            with ProcessPoolExecutor(max_workers=max_workers) as ex:

                futures = {
                    ex.submit(
                        process_member,
                        key,
                        value,
                        data_dir_out=data_dir_out,
                        **kwargs,
                    ): value
                    for value in values
                }

                for future in as_completed(futures):

                    value = futures[future]

                    try:
                        future.result()
                        print(f"Finished {key}: {value}")

                    except Exception as e:
                        print(f"{key} {value} failed: {e}")

        elif parallel_axis == "event":

            # run each member one after another
            # but parallelize events inside

            for value in values:

                process_member_parallel_events(
                    key,
                    value,
                    max_workers=max_workers,
                    data_dir_out=data_dir_out,
                    **kwargs,
                )

        else:
            raise ValueError("parallel_axis must be 'number' or 'event'")


# @profile
def wrapper_impacts_cascades_saving(
    haz,
    ci_network,
    network_params,
    impf_set,
    impf_thresh_set,
    df_dependencies,
    friction_surf,
    region,
    query,
    savename_network,
    iso3=None,
    hazard_type="RF",
    ci_params=None,
    description="",
    load=True,
    save_network=False,
):
    """
    Parameters
    ----------
    haz: Hazard
    ci_network : Network
    exp_list : [exp_health, exp_educ, exp_celltowers, exp_pplant, exp_pline_n, exp_pline_e, exp_ptower,
                exp_road, exp_people]
    df_dependencies : pd.DataFrame
    friction_surf : Hazard
    save_network : bool
        Also save the disrupted, cascaded network (``result_type="network"``)
        under ``query`` plus ``event_date``, as read by ``load_native_run``.

    Returns
    -------
    imp_dict : Dict
        Basic service impacts compared to baseline
    """
    # keep an event-level hazard query for the path hierarchy
    query_haz = query.copy()
    query_haz["dates"] = pd.DatetimeIndex([haz.event_name[0]])
    ci_params = ci_params or {}
    if iso3 is None:
        countries = query.get("countries", ["unknown"])
        iso3 = (
            countries[0]
            if isinstance(countries, (list, tuple)) and countries
            else "unknown"
        )
    print(f"Calculating {haz.event_name}...")

    # IMPACT CALCS
    network_base = cp.deepcopy(ci_network)
    exp_ppl = exposure_from_nodes(network_base, ci_type="people", value_col="counts")
    exp_hc = exposure_from_nodes(network_base, ci_type="healthcare", value=1)
    exp_rd = exposure_from_edges(network_base, ci_type="road", res=500)
    exp_list = [exp_ppl, exp_hc, exp_rd]

    # create nw_impact_object
    nw_impact_calc = NetworkImpactCalc(
        network=network_base,
        impf_set=impf_set,
        impf_thresh_set=impf_thresh_set,
        haz=haz,
        exp_list=exp_list,
    )

    # run impact calculation
    network_disrupted, impact_dict = nw_impact_calc.disrupt_network()

    # IMPACT CASCADES
    nw_calc_disrupted = NetworkCalcs(
        network_disrupted,
        dep_table=df_dependencies,
        friction_surf=friction_surf,
    )

    nw_calc_disrupted.cascade(
        friction_surf=friction_surf,
        rerouting=True,
        access_check_method="routing",
    )

    # CALC IMPACTSTATS
    imp_dict = nwu.make_network_stat(nw_calc_disrupted.network)

    result_params = {
        "iso3": iso3,
        "region": region,
        "hazard_type": hazard_type,
        "event_name": haz.event_name[0],
        "query": query_haz,
        "network_params": network_params,
        "ci_params": ci_params,
        "savename_network": savename_network,
    }

    # SAVE DETAILED NETWORK RESULTS
    save_resultdf(
        nw_calc_disrupted.network,
        PATH_NW_RES,
        result_params=result_params,
    )

    if save_network:
        save_result_aggregate(
            nw_calc_disrupted.network,
            PATH_NW_RES,
            iso3,
            {**query, "event_date": haz.event_name[0]},
            network_params,
            ci_params,
            region=region,
            hazard_type=hazard_type,
            description="disrupted_cascaded",
        )

    return imp_dict
