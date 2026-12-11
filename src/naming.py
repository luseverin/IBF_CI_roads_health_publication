# functions to name files
import pandas as pd

## namings
ci_sht_names = {"road": "rd", "healthcare": "hc", "people": "ppl"}


def make_savename_place(iso3, region):
    """
    Generate a save name based on country and optional bounding box coordinates.

    Args:
        cntry (str): The name of the country.
        bbox (tuple, optional): A tuple containing four float values representing the bounding box
                                coordinates (min_lat, min_lon, max_lat, max_lon). Default is None.

    Returns:
        str: A string representing the save name. If bbox is provided, the format will be
             'cntry_min_lat-min_lon_max_lat-max_lon'. Otherwise, it will return only 'cntry'.
    """
    if region is None:
        return f"{iso3}"
    elif isinstance(region, list):
        return f"{'_'.join([r.replace(' ', '-') for r in region])}_{iso3}"
    else:
        return f"{region}_{iso3}"


def make_savename_infra(ci_type, params, suffixe=""):
    """
    Generate a save name based on critical infrastructure type, parameters, place name, and optional
    suffix.
    Args:
        ci_type (str): The type of critical infrastructure.
        params (dict): A dictionary containing the parameters of the critical infrastructure.
        placename (str): The name of the place.

    Returns:
        str: A string representing the save name. The format will be 'ci_type_param1-param1_val_..._paramN-paramN_val_placename'.
    """
    savename = f"{ci_sht_names[ci_type]}"
    for k, v in params.items():
        if k in [
            "filename",
            "api_key",
            "path_dump",
            "reg_shape",
            "iso3",
            "country",
            "extent",
            "use_fast_filter",
            "link_clusters",
        ]:
            pass
        # elif k == 'rd_flt':
        #    savename += f"_{k}-"+v.split('|')[-1].strip(']').strip('\"')
        elif k in ["len_splt"]:
            savename += f"-{k}{v/1000}"
        else:
            savename += f"-{k}{v}"
    savename += suffixe
    return savename


def make_savename_network(cis_list, dep_params, cis_params, suffixe=""):
    """
    Generate a save name based on critical infrastructure types, dependencies, parameters, place name,
    and optional suffix.

    Args:
        ci_list (list): A list of critical infrastructure types.
        dep_params (dict): A dictionary containing the dependencies parameters.
        ci_params (dict): A dictionary containing the critical infrastructure parameters.
        placename (str): The name of the place.

    Returns:
        str: A string representing the save name. The format will be 'ci1-ci2-...-ciN_dep1-dep1_val_..._depM-depM_val_param1-param1_val_..._paramN-paramN_val_placename'.
    """
    savename_infras = "_".join(
        [make_savename_infra(ci, cis_params[ci]) for ci in cis_list]
    )

    savename = f"nw"
    for k, v in dep_params.items():
        if k in ["ci_type", "criterion"]:
            pass
        elif isinstance(v, dict):
            savename += f"_{k}"
            for k2, v2 in v.items():
                if k2 == "dist":
                    savename += f"-{k2}{v2/1000}"
                else:
                    savename += f"-{k2}{v2}"
        else:
            savename += f"-{k}{v}"
    savename += f"_{savename_infras}{suffixe}"
    return savename


def make_date_name(date_kw):
    if (
        isinstance(date_kw, pd.Timestamp) or isinstance(date_kw, pd.DatetimeIndex)
    ) and len(date_kw) > 1:
        return (
            f"{date_kw.min().strftime('%Y-%m-%d')}-{date_kw.max().strftime('%Y-%m-%d')}"
        )
    else:
        return date_kw[0].strftime("%Y-%m-%d")


def make_haz_filename(
    product,
    countries,
    dates,
    lead_time_days=None,
    number=None,
    preproc=None,
    pp_kwargs=None,
    leadtime_split=None,
    system_version=None,
    suffixe=".nc",
    **kwargs,
):
    """Function to generate name of hazard file in function of query_dict parameters"""
    fcastdatestr = make_date_name(dates)
    ctrstr = "_".join(countries) if len(countries) > 1 else countries[0]
    number = f"mem{number}_" if number is not None else ""
    preproc = "raw" if not preproc else preproc
    system_version = "gf4" if not system_version else system_version
    ltsplit = "split_" if leadtime_split else ""

    if pp_kwargs:
        pp_kwargsstr = "-".join([f"{k}{v}" for k, v in pp_kwargs.items()])
        pp_kwargsstr += "_"
    else:
        pp_kwargsstr = ""

    if lead_time_days is not None:
        ltd_str = lead_time_days
    else:
        ltd_str = ""

    if product == "forecast":
        return (
            f"{ctrstr}_{fcastdatestr}_{ltd_str}lt_{ltsplit}{number}{preproc}_{pp_kwargsstr}{system_version}"
            + suffixe
        )
    else:
        return f"{ctrstr}_{fcastdatestr}_rea" + suffixe


def make_pop_filename(source, year, res, iso3):

    if source == "ghsl":
        filename = f"GHS_POP_E{year}_GLOBE_R2023A_4326_{res}ss_V1_0.tif"
    elif source == "wp":
        if res == 1000:
            if iso3 is None:
                filename = f"global_pop_{year}_CN_1km_R2025A_UA_v1.tif"
            else:
                filename = f"{iso3.lower()}_pop_{year}_CN_1km_R2025A_UA_v1.tif"
        elif res == 100:
            if iso3 is None:
                raise ValueError(
                    "iso3 must be provided for 100m resolution worldpop data"
                )
            filename = f"{iso3.lower()}_pop_{year}_CN_100m_R2025A_v1.tif"
        else:
            raise ValueError(f"Unrecognized resolution {res}")
    else:
        raise ValueError(f"Unrecognized data source {source}")
    return filename
