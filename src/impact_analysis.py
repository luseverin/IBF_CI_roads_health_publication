
import climada_petals.engine.networks.nw_utils as nwu
from src.network_utils import get_tot_pop
def compute_disr_stats(nw_base, nw_disr, services = ['healthcare', 'road']):
    #total population
    tot_pop = get_tot_pop(nw_base)

    #base and disr stats
    base_stats = nwu.number_noservices_df(nw_base.nodes, services=services)
    disr_stats = nwu.number_noservices_df(nw_disr.nodes, services=services)
    for service in services:
        delta = disr_stats[service]-base_stats[service]
        print(f"{service}: {base_stats[service]:.0E} no baseline access ({base_stats[service]/tot_pop*100:.2f}%)")
        print(f"{service}: {delta:.0E} losing access ({delta/tot_pop*100:.2f}%)")
    return base_stats, disr_stats

def get_dir_affected(network_disr):
    return network_disr.nodes.loc[(network_disr.nodes.ci_type == "people"),"imp_dir"].sum()

def get_disrupted_infra(network):
    ci_types = network.nodes.ci_type.unique()
    imp_dict = {}
    for ci_type in ci_types:
        if ci_type == "road":
            imp_dict["road"] = network.edges.loc[(network.edges.ci_type == "road")
                                                 & (network.edges.disrupted)]["distance"].sum(axis=0)
        elif ci_type != "people":
            imp_dict[ci_type] = network.nodes.loc[(network.nodes.ci_type == ci_type)
                                                 & (network.nodes.disrupted)].shape[0]
    return imp_dict

#mark disrupted locations
def mark_disrupted_supply(network_disr, network_base, ci_type):
    #func_thresh = df_dependencies.loc["ci_type"==ci_type, "func_thresh"]
    disr_supply = ((network_disr.nodes[f"actual_supply_{ci_type}_people"] == 0) &
    (network_base.nodes[f"actual_supply_{ci_type}_people"] == 1))
    #(network_disr.nodes['ci_type']==ci_type))
    network_disr.nodes.loc[disr_supply,f"actual_supply_{ci_type}_people"] = -1
    return network_disr

def mark_disrupted_infr(network_disr, network_base, ci_type):
    if ci_type == 'road':
        network_disr.edges["disrupted"] = False
        mask = (network_disr.edges.ci_type == ci_type) & (network_disr.edges.func_tot == 0) & (network_base.edges.func_tot == 1)
        network_disr.edges.loc[mask, "disrupted"] = True
    else:
        network_disr.nodes["disrupted"] = False
        mask = (network_disr.nodes.ci_type == ci_type) & (network_disr.nodes.func_tot == 0) & (network_base.nodes.func_tot == 1)
        network_disr.nodes.loc[mask, "disrupted"] = True
    return network_disr

def mark_disrupted(network_disr, network_base):
    for ci_type in network_base.nodes.ci_type.unique():
        if ci_type != 'people':
            #supply to people
            network_disr = mark_disrupted_supply(network_disr, network_base, ci_type)
            #ci disruptions
            network_disr = mark_disrupted_infr(network_disr, network_base, ci_type)
    return network_disr

