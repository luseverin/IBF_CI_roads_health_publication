import time
import scipy as sp
import copy as cp
import multiprocessing
import datetime as dt

from climada.hazard.base import Hazard
from climada.engine.unsequa import InputVar
from climada_petals.engine.unsequa import CalcCascade
from climada_petals.engine.networks.nw_calcs import NetworkCalcs
from climada_petals.engine.networks.nw_impacts import (
    exposure_from_edges,
    exposure_from_nodes,
)

from climada.util import coordinates as u_coords

from src.utils import *
from src.event_dates import event_dates
from src.naming import *
from src.regions import *
from src.data import *
from src.nw_setup_funcs import *
from src.flood_prep import *
from src.impact_funcs import *
from dotenv import load_dotenv

load_dotenv()

# Define country and regions
cntry = "Somalia"
iso3 = u_coords.country_to_iso(cntry)
adm_lvl = 1
region_agg = "Galmudug"
region = region_name_map[region_agg]
data_dir_haz = DATA_HAZ_FOR  # DATA_HAZ_EXT  # DATA_HAZ_FOR
# [
#    "Bay",
#    "Bakool",
#    "Lower Shabelle",
# ]
if adm_lvl is not None:
    path_to_file = (
        DATA_BOND
        # / f"{iso3.lower()}_admbnda_imwg_nbs_20230829_SHP"
        # / f"ssd_admbnda_adm{adm_lvl}_imwg_nbs_20230829.shp"
        / f"{iso3.lower()}_admin_boundaries.shp"
        / f"{iso3.lower()}_admin{adm_lvl}.shp"
    )
    reg_shape = make_region_shape(
        iso3, adm_level=adm_lvl, regions=region, path_to_file=path_to_file
    )
    bbox = reg_shape.bounds
else:
    # or from bounds dict
    bbox = bounds_dict[cntry][region]
    reg_shape = make_shape_from_bonds(bbox)

if region is not None:
    savename_place = make_savename_place(iso3, region)
else:

    savename_place = make_savename_place(iso3, iso3)

# Unsequa calc parameters
N = 2**8  # number of realizations
unc_components = ["nw", "haz", "impf"]  # uncertainty components ("haz, "nw", "impf")
order_sample = True  # whether to order samples
n_proc = 8  # number of processes for parallelization

## Dates
event_dates_dict = event_dates[cntry]
dates_event_all = make_event_daterange(event_dates_dict)  # year month day

## Preload require data
friction_surf = None
# friction_surf = Hazard("FRIC").from_raster(
#    PATH_FRICTION, geometry=[reg_shape.convex_hull.buffer(0.1)]
# )

## Define InputVars
## NETWORKS
ci_types = ["road", "healthcare", "people"]  #'healthcare'

ci_params_default = {
    "road": {
        "src": "osmnx_pbf",
        "len_splt": 2000,
        "link_clusters": True,
        "rd_flt": 5,
        "path_dump": osm_flex.download.get_country_geofabrik(iso3),
    },
    "healthcare": {
        "src": "pub",
        "path_dump": osm_flex.download.get_country_geofabrik(iso3),
        "api_key": os.getenv("HEALTHSITES_API_KEY"),
        #'filename':'sub-saharan_health_facilities.xlsx',
    },
    "people": {
        "src": "wp",
        "extent": reg_shape,
        "iso3": iso3,
        # "res": 1000,
        # "yr": 2020,
        "up_fct": 0.5,  # default0.5,
        "ppl_ctf": 0.0,  # default 0.02
    },
}


nw_params_default = {
    "ppl_hc": {
        "dist": 50000,  # meters
        "dur": 90,  # min, walking
        "k": 1,  # number of links
    },
    "ppl_rd": {
        "dist": 2000,  # meters
        "dur": 60,  # min, walking
        "k": 1,
    },
    "hc_rd": {
        "dist": np.inf,  # meters
        "k": 2,
    },
}

# possible IV params values
# ppl_res = [100, 1000]
ppl_src = ["wp", "ghsl"]
hc_src = ["pub", "osm"]
rd_src = ["osmnx_pbf", "grip"]
# rd_filter = ["tertiary", "unclassified", "residential"]
ppl_hc_dist = [25000, 75000]
ppl_rd_dist = [1000, 3000]


# Define nw input function
def nw_func(  # ci_params_ppl_res,
    ci_params_ppl_src,
    ci_params_hc_src,
    ci_params_rd_src,
    # ci_params_rd_filter,
    nw_params_ppl_hc_dist,
    nw_params_ppl_rd_dist,
    # nw_params_default=nw_params_default,
    # ci_params_default=ci_params_default,
    # ci_types=ci_types,
    # df_dependencies=df_dependencies,
    # friction_surf=friction_surf
):
    """Load network object with specific parameters"""
    nw_params = cp.deepcopy(nw_params_default)
    ci_params = cp.deepcopy(ci_params_default)
    # first update nw params with IV values
    # ci_params["people"]["res"] = ppl_res[int(ci_params_ppl_res)]
    ci_params["people"]["src"] = ppl_src[int(ci_params_ppl_src)]
    ci_params["healthcare"]["src"] = hc_src[int(ci_params_hc_src)]
    ci_params["road"]["src"] = rd_src[int(ci_params_rd_src)]
    # ci_params["road"]["rd_flt"] = int(ci_params_rd_filter)
    nw_params["ppl_hc"]["dist"] = ppl_hc_dist[int(nw_params_ppl_hc_dist)]
    nw_params["ppl_rd"]["dist"] = ppl_rd_dist[int(nw_params_ppl_rd_dist)]

    physical_dependencies = pd.DataFrame(
        [
            {
                "source": "road",
                "target": "healthcare",
                "link": "road",
                "n_links": nw_params_default["hc_rd"]["k"],
                "thresh_dist": nw_params["hc_rd"]["dist"],
                "bidir_link": False,
            },
            {
                "source": "road",
                "target": "people",
                "n_links": nw_params_default["ppl_rd"]["k"],
                "thresh_dist": nw_params["ppl_rd"]["dist"],
                "link": "road",
                "bidir_link": False,
            },
        ]
    )

    df_dependencies = make_df_dep(cis=ci_types, **nw_params)

    network = nw_setup_wrapper(
        reg_shape,
        savename_place,
        ci_types,
        ci_params,
        nw_params,
        df_dependencies,
        physical_dependencies,
        friction_surf=friction_surf,
        initiate=True,
        load=True,
        save=True,
    )
    # trigger initial cascade to update network with functionality states and accessibilities
    nw_calcs = NetworkCalcs(network, dep_table=df_dependencies)
    nw_calcs.cascade(rerouting=True)
    network = nw_calcs.network

    exp_ppl = exposure_from_nodes(network, ci_type="people", value_col="counts")
    exp_hc = exposure_from_nodes(network, ci_type="healthcare", value=1)
    exp_rd = exposure_from_edges(network, ci_type="road", res=500)
    exp_list = [exp_ppl, exp_hc, exp_rd]
    return network, df_dependencies, exp_list


nw_distr = {
    # "ci_params_ppl_res" : sp.stats.randint(low=0,high=2),
    "ci_params_ppl_src": sp.stats.randint(low=0, high=2),
    "ci_params_hc_src": sp.stats.randint(low=0, high=2),
    "ci_params_rd_src": sp.stats.randint(low=0, high=2),
    # "ci_params_rd_filter": sp.stats.randint(low=4, high=7),
    "nw_params_ppl_hc_dist": sp.stats.randint(low=0, high=2),
    "nw_params_ppl_rd_dist": sp.stats.randint(low=0, high=2),
}
nw_iv = InputVar(nw_func, nw_distr)

if "nw" not in unc_components:
    # load default network (use rd_filter=5 for unclassified)
    nw_iv = nw_iv.evaluate(
        ci_params_ppl_src=0,
        ci_params_hc_src=0,
        ci_params_rd_src=1,
        # ci_params_rd_filter=5,
        nw_params_ppl_hc_dist=0,
        nw_params_ppl_rd_dist=0,
    )

## HAZARD
haz_distr = {
    # "member": sp.stats.randint(low=0, high=50),
    # "lead_time": sp.stats.randint(low=0, high=3),
    "quantile": sp.stats.randint(low=0, high=3),
    "flood_protection": sp.stats.randint(low=0, high=2),
}

haz_type = "RF"
# forecast_init_dates = make_lead_time_range(event_date, lead_time_days)

query_forecast = {
    "product": "forecast",
    "countries": [iso3],
    "region": reg_shape.bounds,
    "dates": dates_event_all,
    "lead_time_days": 5,
    "preproc": "max_step_qt_mem",
    "leadtime_split": False,
    "pp_kwargs": {"qt": 0.5},
}

quantile_list = [0.1, 0.5, 0.9]
lead_time_list = [1, 5, 10]
flood_vars = ["flood_depth", "flood_depth_flopros"]


def load_flood_helper(query, reduce_dim="time"):
    ds_flood = make_flood_data_g4(
        query, save=False, load=True, data_dir_out=data_dir_haz
    )

    if reduce_dim:
        ds_flood = ds_flood.max(dim=reduce_dim)

    if "time" not in ds_flood.dims:
        ds_flood = ds_flood.expand_dims(time=pd.DatetimeIndex([dates_event_all.max()]))

    return ds_flood


# ------------------------------------------------------------------
# Build dataset
# ------------------------------------------------------------------
if "quantile" in haz_distr.keys():

    quantile_datasets = []

    for qt in quantile_list:

        query_qt = query_forecast.copy()
        query_qt.update({"pp_kwargs": {"qt": qt}})

        # ----------------------------------------------------------
        # If lead time is also part of the distribution
        # ----------------------------------------------------------
        if "lead_time" in haz_distr.keys():

            lead_datasets = []

            for lead_time in lead_time_list:

                query_lt = query_qt.copy()
                query_lt["lead_time_days"] = lead_time

                ds_lt = load_flood_helper(query_lt)
                lead_datasets.append(ds_lt)

            # concatenate lead times
            ds_qt = xr.concat(
                lead_datasets, dim=pd.Index(lead_time_list, name="lead_time")
            )

        else:
            ds_qt = load_flood_helper(query_qt)

        quantile_datasets.append(ds_qt)

    # concatenate quantiles
    ds_flood_all = xr.concat(
        quantile_datasets, dim=pd.Index(quantile_list, name="quantile")
    )

else:
    if "lead_time" in haz_distr.keys():
        lead_datasets = []
        for lead_time in lead_time_list:
            query_lt = query_forecast.copy()
            query_lt["lead_time_days"] = lead_time
            ds_lt = load_flood_helper(query_lt)
            lead_datasets.append(ds_lt)
        # concatenate lead times
        ds_flood_all = xr.concat(
            lead_datasets, dim=pd.Index(lead_time_list, name="lead_time")
        )
    else:
        ds_flood_all = load_flood_helper(query_forecast)
ds_flood_all.compute()  # compute to avoid lazy loading issues with dask


def haz_func(
    flood_protection=0,
    member=None,
    lead_time=None,
    quantile=None,
    ds_flood=ds_flood_all,
):
    if lead_time is not None:
        ds_flood = ds_flood.isel(lead_time=int(lead_time))
    if quantile is not None:
        ds_flood = ds_flood.isel(quantile=int(quantile))
    if member is not None:
        ds_flood = ds_flood.isel(member=int(member))
    # make haz file
    haz = hazard_series_from_dataset(
        ds_flood, intensity=flood_vars[int(flood_protection)], event_dim="time"
    )
    # del ds_flood_sel
    return haz


haz_iv = InputVar(haz_func, haz_distr)

if "haz" not in unc_components:
    haz_iv = haz_iv.evaluate(
        quantile=2, lead_time=0, flood_protection=0
    )  # use 0.9 quantile as default hazard


# IMPACT FUNCTIONS
# make impact functions
def make_step_impf(thresh, haz_type, ci_type):
    step_impf = ImpactFunc()
    step_impf.id = ci_type
    step_impf.haz_type = haz_type
    step_impf.name = ci_type
    step_impf.intensity_unit = "m"
    step_impf.intensity = np.array([0, 0.99 * thresh, thresh, 2 * thresh, 10 * thresh])
    step_impf.mdd = np.array([0, 0, 1, 1, 1])
    step_impf.paa = np.sort(np.linspace(1, 1, num=5))
    step_impf.check()
    return step_impf


def impf_func(impfth_road, impfth_healthcare, impfth_people):
    thresholds = [0.3, 0.7]
    th_road = thresholds[int(impfth_road)]
    th_healthcare = thresholds[int(impfth_healthcare)]
    th_people = thresholds[int(impfth_people)]
    impf_set = ImpactFuncSet()
    impf_set.append(make_step_impf(th_people, "RF", "people"))
    impf_set.append(make_step_impf(th_healthcare, "RF", "healthcare"))
    impf_set.append(make_step_impf(th_road, "RF", "road"))
    thresh_func_dict = {
        "people": th_people,
        "healthcare": th_healthcare,
        "road": th_road,
    }
    return impf_set, thresh_func_dict


impf_distr = {
    "impfth_road": sp.stats.randint(low=0, high=2),
    "impfth_healthcare": sp.stats.randint(low=0, high=2),
    "impfth_people": sp.stats.randint(low=0, high=2),
}
impf_iv = InputVar(impf_func, impf_distr)
if "impf" not in unc_components:
    impf_iv = impf_iv.evaluate(impfth_road=1, impfth_healthcare=1, impfth_people=1)


## Compute uncertainty and sensitivity using default methods
calc_imp = CalcCascade(nw_iv, impf_iv, haz_iv, ci_types)
output_imp = calc_imp.make_sample(N=N, sampling_kwargs={"skip_values": 2 * N})
order_by = [
    "ci_params_ppl_src",
    "ci_params_hc_src",
    "ci_params_rd_src",
    "ci_params_rd_filter",
    "nw_params_ppl_hc_dist",
    "nw_params_ppl_rd_dist",
    "quantile",
    "lead_time_days",
    "flood_protection",
    "impfth_road",
    "impfth_healthcare",
    "impfth_people",
]
order_by = [x for x in order_by if x in output_imp.samples_df.columns]
if order_sample:
    output_imp.order_samples(by_parameters=order_by)  # order sample for efficiency

# remarks, 44 samples in 8 min without parallelization = 5.4 samples per minute
if __name__ == "__main__":
    # measure time
    start = time.time()
    # uncertainty
    output_imp = calc_imp.uncertainty(output_imp, friction_surf, processes=n_proc)

    # reorder samples back in place
    if order_sample:
        idx = output_imp.samples_df.index.values
        output_imp.samples_df.sort_index(inplace=True)
        for metric in output_imp.uncertainty_metrics:
            df = output_imp.__dict__[metric + "_unc_df"]
            df.index = idx
            df.sort_index(inplace=True)
            output_imp.__dict__[metric + "_unc_df"] = df

    # sensitivity
    output_imp = calc_imp.sensitivity(output_imp)

    end = time.time()
    print("Time taken: " + str(end - start))

    # save
    fn = "unsequa"
    for comp in unc_components:
        fn += "-" + comp
    for key in nw_distr.keys():
        fn += "-" + key
    for key in haz_distr.keys():
        fn += "-" + key
    for key in impf_distr.keys():
        fn += "-" + key
    fn += f"_{region}_N{N:d}_{dt.date.today().strftime('%d%m%y')}.hdf5"

    output_imp.to_hdf5(PATH_UNSEQUA / fn)

    multiprocessing.active_children()  # Force cleanup of active processes
