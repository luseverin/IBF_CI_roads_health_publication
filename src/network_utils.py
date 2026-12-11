##nw utils
import os
import geopandas as gpd
import pandas as pd
import numpy as np
import copy as cp
from climada_petals.engine.networks.nw_base import Network
from src.data import *


def get_tot_pop(network):
    """Compute total population from network."""
    return network.nodes[network.nodes.ci_type == "people"].counts.sum()


def initialize_funcstates(network):
    """
    initialize funcstates
    """
    network.edges[["func_internal", "func_tot"]] = 1.0
    network.nodes[["func_internal", "func_tot"]] = 1.0
    network.edges["imp_dir"] = 0.0
    network.nodes["imp_dir"] = 0.0
    return network


def initialize_capacity(network, source, target):
    network.nodes[f"capacity_{source}_{target}"] = 0.0
    network.nodes.loc[
        network.nodes["ci_type"] == f"{source}", f"capacity_{source}_{target}"
    ] = 1.0
    network.nodes.loc[
        network.nodes["ci_type"] == f"{target}", f"capacity_{source}_{target}"
    ] = -1.0
    return network


def initialize_supply(network, source):
    network.nodes[f"actual_supply_{source}_people"] = 0.0
    network.nodes.loc[
        network.nodes["ci_type"] == "people", f"actual_supply_{source}_people"
    ] = 1.0
    return network


def make_df_dep(
    df_default="new_base_dependencies.csv",
    cis=["healthcare", "road", "people"],
    **dep_params,
):
    """
    Generate a DataFrame containing the dependencies parameters.
    Args:
        dep_params (dict): A dictionary containing the dependencies parameters.
    Returns:
        pandas.DataFrame: A DataFrame containing the dependencies parameters.
    """
    # load default dependencies
    df_dependencies = pd.read_csv(
        os.path.join(PATH_DEPS, df_default), sep=",", header=0
    )
    # get rid of unused cis
    df_dependencies = df_dependencies[
        df_dependencies.source.isin(cis) & df_dependencies.target.isin(cis)
    ].copy()

    # refine dependency table
    df_dependencies["thresh_dur"] = None
    df_dependencies["conditions"] = None
    df_dependencies["conditions"] = df_dependencies["conditions"].astype(object)
    df_dependencies.loc[np.isnan(df_dependencies.thresh_dist), "thresh_dist"] = np.inf

    # add link semantics expected by new network engine
    df_dependencies["link_condition"] = "distance"
    df_dependencies["bidir_link"] = False
    df_dependencies["via_link"] = df_dependencies["source"]

    # add row-specific overrides
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "healthcare")
            & (df_dependencies["target"] == "people")
        ),
        "thresh_dist",
    ] = dep_params["ppl_hc"]["dist"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "healthcare")
            & (df_dependencies["target"] == "people")
        ),
        "thresh_dur",
    ] = dep_params["ppl_hc"]["dur"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "healthcare")
            & (df_dependencies["target"] == "people")
        ),
        "n_links",
    ] = dep_params["ppl_hc"]["k"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "healthcare")
            & (df_dependencies["target"] == "people")
        ),
        "link_condition",
    ] = "distance"
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "healthcare")
            & (df_dependencies["target"] == "people")
        ),
        "via_link",
    ] = "road"

    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "people")
        ),
        "thresh_dist",
    ] = dep_params["ppl_rd"]["dist"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "people")
        ),
        "thresh_dur",
    ] = dep_params["ppl_rd"]["dur"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "people")
        ),
        "n_links",
    ] = dep_params["ppl_rd"]["k"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "people")
        ),
        "link_condition",
    ] = "edgecond"
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "people")
        ),
        "via_link",
    ] = "road"

    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "healthcare")
        ),
        "n_links",
    ] = dep_params["hc_rd"]["k"]
    df_dependencies.loc[
        (
            (df_dependencies["source"] == "road")
            & (df_dependencies["target"] == "healthcare")
        ),
        "via_link",
    ] = "road"

    # default: assume distance-based dependency through the source infrastructure
    df_dependencies["link_condition"] = df_dependencies["link_condition"].fillna(
        "distance"
    )
    df_dependencies["via_link"] = df_dependencies["via_link"].fillna(
        df_dependencies["source"]
    )

    return df_dependencies


def nw_zoom(network, bounds):
    """
    Zoom into a specific geographic area of the network based on given bounds.

    Args:
        network (Network): The network to be zoomed into.
        bounds (tuple): A tuple containing four float values representing the bounding box
                        coordinates (min_lat, min_lon, max_lat, max_lon).

    Returns:
        Network: A new network instance that includes only the nodes and edges within the specified bounds.
    """

    network_zoomed = cp.deepcopy(network)
    network_zoomed.edges = network_zoomed.edges.cx[
        bounds[0] : bounds[2], bounds[1] : bounds[3]
    ]
    network_zoomed.nodes = network_zoomed.nodes.cx[
        bounds[0] : bounds[2], bounds[1] : bounds[3]
    ]
    return network_zoomed
