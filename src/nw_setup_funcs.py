### Functions for the preparation of the exposures and ci networks

## Import libraries
from climada_petals.engine.networks.nw_preps import (
    ordered_network,
    reset_ids,
)
from climada_petals.engine.networks.nw_base import Network
from climada_petals.engine.networks.nw_calcs import NetworkCalcs

from src.data import *
from src.utils import *
from src.nw_prep import *
from src.naming import *
from src.network_utils import *


## General functions
def nw_setup_wrapper(
    reg_shape,
    savename_place,
    ci_types,
    ci_params,
    nw_params,
    df_dependencies,
    physical_dependencies,
    friction_surf=None,
    initiate=True,
    load=False,
    save=True,
):
    """Wrapper function to set up networks."""

    ci_data = {}  # dictionary to store processed data
    savename_nw = make_savename_network(ci_types, nw_params, ci_params)
    savename_nw = f"{savename_place}_{savename_nw}"
    # first check if network already exists
    if (
        any(
            os.path.exists(os.path.join(PATH_SAVE_NW, f"{savename_nw}{ext}"))
            for ext in ["_edges", "_nodes"]
        )
        and load
    ):
        print(f"{savename_nw} already exists. Skipping...")
        return (PATH_SAVE_NW, savename_nw)

    # check if data already exists
    for ci_type in ci_types:
        savename_infra = make_savename_infra(ci_type, ci_params[ci_type])
        savename_infra = f"{savename_place}_{savename_infra}"
        if os.path.exists(os.path.join(PATH_INFRAS, f"{savename_infra}.zip")) and load:
            print(f"{savename_infra} already exists. Skipping...")
            ci_data[ci_type] = Network.load_network_zip(PATH_INFRAS, savename_infra)
        elif ci_type in ci_proc_funcs.keys():
            print(f"Processing {ci_type}...")
            ci_data[ci_type] = ci_prep(ci_type, reg_shape, **ci_params[ci_type])
            ci_data[ci_type].save_network_zip(PATH_INFRAS, savename_infra)
        else:
            print(f"{ci_type} not recognized.")

    ## Network setup
    network = setup_network(
        ci_data,
        df_dependencies,
        physical_dependencies,
        friction_surf,
        initiate=initiate,
    )

    ## Save processed data
    if save:
        network.save_network_zip(PATH_SAVE_NW, savename_nw)

    return network


def setup_network(
    ci_data,
    df_dependencies,
    physical_dependencies,
    friction_surf=None,
    initiate=True,
):
    """Wrapper function to set up a network."""

    # build base network and prepare network calculator
    cis_network = Network.from_networks(list(ci_data.values()))
    nw_calc = NetworkCalcs(cis_network, df_dependencies, friction_surf)

    # add physical links (e.g., roads) using new GraphCalcs API
    nw_calc.add_physical_links(physical_dependencies)

    # initialize functional states and capacities/supply
    if initiate:
        nw_calc.initialize_base_state()

    # build dependency edges according to dependency table
    nw_calc.setup_dependencies()

    return nw_calc.network


def make_dependencies(network, df_dependencies, friction_surf, criterion="both"):
    # legacy wrapper retained for compatibility: rebuild dependencies using NetworkCalcs
    nw_calc = NetworkCalcs(network, df_dependencies)
    nw_calc.setup_dependencies()

    nw_calc.network = reset_ids(nw_calc.network)
    nw_calc.network.edges["orig_id"] = nw_calc.network.edges["id"]
    nw_calc.network.nodes["orig_id"] = nw_calc.network.nodes["id"]
    nw_calc.network = ordered_network(nw_calc.network)
    nw_calc.graph_calc.invalidate()

    return nw_calc.network
