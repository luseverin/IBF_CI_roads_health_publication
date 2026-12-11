## Import libraries
import osmnx as ox
import networkx as nx
import numpy as np
import igraph as ig
import geopandas as gpd
import pandas as pd
import osm_flex
import osm_flex.download
import osm_flex.extract
import requests
import momepy as mom


from glob import glob
from shapely.geometry import Point, LineString
from shapely.ops import substring

from climada_petals.engine.networks.nw_preps import (
    simplified_network,
    ordered_network,
    add_attributes,
)
from climada_petals.engine.networks.nw_base import Network
from climada_petals.engine.networks import nw_utils as nwu
from climada_petals.engine.networks.nw_calcs import NetworkCalcs
from climada_petals.entity.exposures import osm_dataloader as osm

from src.data import *
from src.utils import *
from src.naming import *

import urllib.request
import logging
import zipfile
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# Ensure this module logs to stdout by default (useful in notebooks). Avoids duplicate
# handlers if another configuration is already in place.
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    LOGGER.addHandler(_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


## CI process
## Population
def get_ghsl_data(save_path, year=2025, res=30):
    """
    Download and extract GHSL population data.

    This function downloads a specified year's Global Human Settlement Layer (GHSL)
    population data at a given resolution, extracts the file, and saves it to the
    specified directory. If the file already exists, it logs a message and skips the download.

    Parameters:
    save_path (str or Path): Directory where the downloaded and extracted files will be saved.
    year (int, optional): The year of the population data to download. Defaults to 2025.
    res (int, optional): The spatial resolution of the data in arcseconds.
                         Possible values 3ss, 30ss. Defaults to 30.

    """

    download_url = (
        GHSL_URL
        + f"GHS_POP_GLOBE_R2023A/GHS_POP_E{year}_GLOBE_R2023A_4326_{res}ss"
        + f"/V1-0/GHS_POP_E{year}_GLOBE_R2023A_4326_{res}ss_V1_0.zip"
    )

    filename = download_url.split("/")[-1]
    local_filepath_zip = Path(save_path, filename)
    local_filepath = Path(save_path, filename.replace(".zip", ".tif"))

    if not Path(local_filepath).is_file():
        LOGGER.info(f"Downloading file as {local_filepath}")
        urllib.request.urlretrieve(download_url, local_filepath_zip)
        # extract zipfile
        with zipfile.ZipFile(local_filepath_zip, "r") as zip_ref:
            zip_ref.extract(filename.replace(".zip", ".tif"), save_path)
        # remove zipfile
        local_filepath_zip.unlink()

    else:
        LOGGER.info(f"file already exists as {local_filepath}")


def get_pop_data(source, upscale_fact, **kwargs):
    extent = kwargs.pop("extent", None)
    if extent is None:
        LOGGER.warning(
            "No extent provided for population data. Defaulting to country extent."
        )
        iso3 = kwargs.pop("iso3")
        extent = make_region_shape(iso3, adm_level=0)
    else:
        iso3 = None  # not needed if we have an extent to crop to
    if source == "ghsl":
        year = kwargs.pop("year", 2025)
        res = kwargs.pop("res", 30)
    elif source == "wp":
        year = kwargs.pop("year", 2020)
        res = kwargs.pop("res", 1000)

    filename = make_pop_filename(source, year, res, iso3)
    if not Path(PATH_DATA_EXP / filename).is_file():
        if source == "wp":
            nwu.get_worldpop_data(PATH_DATA_EXP, iso3=iso3, year=year, res=res)
        elif source == "ghsl":
            get_ghsl_data(PATH_DATA_EXP, res=res, year=year)
        else:
            raise ValueError(f"Unrecognized data source {source}")
    return nwu.load_resampled_raster(
        PATH_DATA_EXP / filename, upscale_fact, extent=extent
    )


## CI prep
def ci_prep(ci_type, reg_shape, **params):
    """General wrapper function for CI data prep. Calls specific prep functions."""
    params["reg_shape"] = reg_shape  # need to be passed on for road prep
    nw_or_gdf = ci_proc_funcs[ci_type](
        **params
    )  # directly a network for road, gdf else

    # post processing
    if ci_type == "road":
        network = nw_or_gdf  # is already a network
    else:
        # crop to shape
        nw_or_gdf = crop_gdf_shape(nw_or_gdf, reg_shape)
        network = Network(nodes=nw_or_gdf)
        network = simplified_network(network)
        network = ordered_network(network)
        network = add_attributes(network, {"ci_type": ci_type})
    return network


def pop_prep(**params):
    """Wrapper function to prepare people network data."""
    source = params.pop("src")
    year = params.pop("year", None)
    upscale_fact = params.pop("up_fct", 1)
    ppl_cutoff = params.pop("ppl_ctf", 0)
    # Load and process people data
    gdf_people = get_pop_data(source, upscale_fact, **params)
    gdf_people["latitude"] = gdf_people.geometry.y
    gdf_people["longitude"] = gdf_people.geometry.x
    pop_thresh = nwu.get_pop_cutoff(gdf_people, ppl_cutoff)
    gdf_people["value"] = gdf_people["counts"]
    gdf_people = gdf_people[gdf_people.value >= pop_thresh].reset_index(drop=True)
    return gdf_people


def road_prep(reg_shape, **params):
    """Wrapper function to prepare road network data."""
    if params["src"] == "osmnx":
        network = road_prep_osmnx(reg_shape, **params)
    elif params["src"] == "osm":
        network = road_prep_osm(reg_shape, **params)
    elif params["src"] == "osm_hybrid":
        network = road_prep_osm_hybrid(reg_shape, **params)
    elif params["src"] == "osmnx_pbf":
        network = road_prep_osmnx_pbf(reg_shape, **params)
    elif params["src"] == "grip":
        network = road_prep_GRIP(reg_shape, **params)
    else:
        raise ValueError(f'Unrecognized data source {params["src"]}')
    if params.get("link_clusters", False) and params["src"] not in [
        "osmnx",
        "osmnx_pbf",
        "osm_hybrid",
    ]:
        max_iter = params.get("max_iter", 5)
        dist_thresh = params.get("dist", np.inf)
        # link clusters
        road_nw_calc = NetworkCalcs(network, dep_table=None)
        road_nw_calc.merge_clusters(
            ci_type="road", max_iter=max_iter, dist_thresh=dist_thresh
        )
        network = road_nw_calc.network
    return network


def healthcare_prep(**params):
    """Wrapper function to prepare healthcare network data."""
    if params["src"] == "osm":
        ci_gdf = ci_prep_osm(ci_type="healthcare", **params)
    elif params["src"] == "pub":
        ci_gdf = health_prep_pub(**params)
    elif params["src"] == "hsio":
        ci_gdf = healthcare_prep_hsio(**params)
    else:
        raise ValueError(f'Unrecognized data source {params["src"]}')
    return ci_gdf


def _apply_osmnx_overpass_settings(params):
    """Apply optional OSMnx query settings for a single call and return old values."""
    param_to_setting = {
        "overpass_max_query_area_size": "max_query_area_size",
        "overpass_requests_timeout": "requests_timeout",
        "overpass_memory": "overpass_memory",
        "overpass_url": "overpass_url",
        "overpass_rate_limit": "overpass_rate_limit",
        "overpass_url": "overpass_url",
    }

    old_values = {}
    for param_name, setting_name in param_to_setting.items():
        value = params.get(param_name)
        if value is not None and hasattr(ox.settings, setting_name):
            old_values[setting_name] = getattr(ox.settings, setting_name)
            setattr(ox.settings, setting_name, value)
    return old_values


def _restore_osmnx_overpass_settings(old_values):
    """Restore OSMnx settings changed by _apply_osmnx_overpass_settings."""
    for setting_name, previous_value in old_values.items():
        setattr(ox.settings, setting_name, previous_value)


def road_prep_osmnx(reg_shape, **params):
    """Wrapper function to prepare road network data.

    Optional params for large AOIs:
      - overpass_max_query_area_size (m^2)
      - overpass_requests_timeout (seconds)
      - overpass_memory (bytes)
      - overpass_url (endpoint URL)
      - overpass_rate_limit (bool)
      - use_fast_filter (bool, default False): if True, query with drive filter
        and post-filter locally instead of using custom server-side regex filter.
        Much faster for large AOIs due to Overpass query optimization.
    """

    old_ox_settings = _apply_osmnx_overpass_settings(params)

    try:
        # Option 1: Fast filter (query drive, post-filter locally)
        use_fast = params.get("use_fast_filter", False)

        if use_fast:
            # Query with built-in drive filter (fast Overpass path)
            osmnx_rd = ox.graph_from_polygon(
                reg_shape,
                network_type="drive",
                custom_filter=None,  # Use default drive constraints
                simplify=False,
            )
            # Now filter by highway class on the simplified graph
            osmnx_rd = _filter_graph_by_highway_class(osmnx_rd, params.get("rd_flt"))
        else:
            # Option 2: Original slow custom filter (server-side)
            if params.get("rd_flt") is not None:
                rd_flt = make_filter_from_id(params["rd_flt"])
            else:
                rd_flt = None
            # load using osmnx
            osmnx_rd = ox.graph_from_polygon(
                reg_shape,
                network_type="drive",
                custom_filter=rd_flt,  # see https://wiki.openstreetmap.org/wiki/Key:highway
                simplify=False,
            )
        # simplify the network
        osmnx_rd_simp = ox.simplify_graph(osmnx_rd)

        # split long edges
        if params.get("len_splt") is not None:
            osmnx_rd_simp = split_long_edges_connected(
                osmnx_rd_simp, params["len_splt"]
            )

        # from nxgraph to igraph
        ig_rd_simp = ig.Graph.from_networkx(osmnx_rd_simp)

        # from igraph to network
        crs = osmnx_rd_simp.graph.get("crs", "EPSG:4326")
        nodes, edges = ig_to_nodes_edges(ig_rd_simp, crs)

        # network
        # network = make_ordered_network(nodes, 'road', edges=edges)
        network = Network(nodes=nodes, edges=edges)
        network = ordered_network(network)
        network = add_attributes(network, {"ci_type": "road"})
        return network
    finally:
        _restore_osmnx_overpass_settings(old_ox_settings)


## Road network from a local OSM extract, built with OSMnx (no Overpass)
_RD_LINK_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def _find_osmium():
    """Return the path to the osmium command-line tool, or raise a helpful error."""
    exe = shutil.which("osmium")
    if exe is None:
        # Jupyter kernels do not always have the env's bin folder on PATH
        candidate = Path(sys.prefix) / "bin" / "osmium"
        if candidate.exists():
            exe = str(candidate)
    if exe is None:
        raise RuntimeError(
            "osmium-tool not found. Install it in this environment with "
            "'conda install -c conda-forge osmium-tool' and restart the kernel."
        )
    return exe


def _highway_values(rd_flt):
    """OSM highway values to keep for a given rd_flt level.

    Mirrors the Overpass regex built by make_filter_from_id, which also matches the
    *_link variants (e.g. 'primary' matches 'primary_link'). With rd_flt=None, an
    approximation of OSMnx's 'drive' network is used.
    """
    classes = RD_FLT_CHOICES if rd_flt is None else RD_FLT_CHOICES[: int(rd_flt) + 1]
    values = list(classes) + [f"{c}_link" for c in classes if c in _RD_LINK_CLASSES]
    if rd_flt is None:
        values += ["living_street", "road"]
    return values


def _extract_roads_osm_xml(path_dump, polygon, highway_values, out_dir=None):
    """Clip a PBF dump to a polygon and keep only road ways, written as OSM XML.

    Uses osmium-tool. Results are cached in out_dir (default: data/osm_extracts),
    keyed on the dump file, polygon and highway values.
    """
    out_dir = Path(out_dir) if out_dir is not None else PATH_DATA / "osm_extracts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path_dump = Path(path_dump)
    key = hashlib.sha1(
        "|".join(
            [
                path_dump.name,
                str(int(path_dump.stat().st_mtime)),
                polygon.wkb_hex,
                ",".join(highway_values),
            ]
        ).encode("utf-8")
    ).hexdigest()[:12]
    xml_path = out_dir / f"roads_{key}.osm"
    if xml_path.exists():
        LOGGER.info(f"Using cached road extract {xml_path}")
        return xml_path

    osmium = _find_osmium()
    poly_path = out_dir / f"poly_{key}.geojson"
    clip_path = out_dir / f"clip_{key}.osm.pbf"
    tmp_path = out_dir / f"roads_{key}.tmp.osm"
    gpd.GeoSeries([polygon], crs="EPSG:4326").to_file(poly_path, driver="GeoJSON")

    LOGGER.info(f"Clipping {path_dump.name} to region with osmium...")
    subprocess.run(
        [osmium, "extract", "-p", str(poly_path), "-s", "complete_ways",
         "--overwrite", "-o", str(clip_path), str(path_dump)],
        check=True,
    )
    LOGGER.info(f"Keeping highway classes: {highway_values}")
    subprocess.run(
        [osmium, "tags-filter", str(clip_path), "w/highway=" + ",".join(highway_values),
         "--overwrite", "-o", str(tmp_path)],
        check=True,
    )
    # only give the file its final name once complete, so a failed run is never reused
    tmp_path.rename(xml_path)
    return xml_path


def _osmnx_graph_to_network(osmnx_rd, params):
    """Same post-processing as road_prep_osmnx: simplify, split, convert to Network."""
    osmnx_rd_simp = ox.simplify_graph(osmnx_rd)
    if params.get("len_splt") is not None:
        osmnx_rd_simp = split_long_edges_connected(osmnx_rd_simp, params["len_splt"])
    ig_rd_simp = ig.Graph.from_networkx(osmnx_rd_simp)
    crs = osmnx_rd_simp.graph.get("crs", "EPSG:4326")
    nodes, edges = ig_to_nodes_edges(ig_rd_simp, crs)
    network = Network(nodes=nodes, edges=edges)
    network = ordered_network(network)
    network = add_attributes(network, {"ci_type": "road"})
    return network


def road_prep_osmnx_pbf(reg_shape, **params):
    """Road network from a local Geofabrik PBF dump, built with OSMnx.

    Same result as road_prep_osmnx, but the OSM data come from params["path_dump"]
    instead of the Overpass API. Reproduces graph_from_polygon's defaults
    (500 m periphery buffer, truncation to reg_shape, largest connected component).
    Requires osmium-tool in the environment.

    Parameters:
        reg_shape: region polygon (EPSG:4326)
        path_dump: path to a country or region PBF file
        rd_flt: road filter level (0=motorway, ..., 6=residential), None for 'drive'
        len_splt: threshold for splitting long edges (meters)
    """
    # buffer by 500 m as graph_from_polygon does (clean_periphery=True)
    poly_proj, crs_utm = ox.projection.project_geometry(reg_shape)
    poly_buff, _ = ox.projection.project_geometry(
        poly_proj.buffer(500), crs=crs_utm, to_latlong=True
    )
    xml_path = _extract_roads_osm_xml(
        params["path_dump"], poly_buff, _highway_values(params.get("rd_flt"))
    )

    LOGGER.info(f"Building OSMnx graph from {xml_path.name}...")
    G_buff = ox.graph_from_xml(xml_path, bidirectional=False, simplify=False, retain_all=True)
    G_buff = ox.truncate.truncate_graph_polygon(G_buff, poly_buff, retain_all=True)
    osmnx_rd = ox.truncate.truncate_graph_polygon(G_buff, reg_shape, retain_all=False)
    spn = ox.stats.count_streets_per_node(G_buff, nodes=osmnx_rd.nodes)
    nx.set_node_attributes(osmnx_rd, values=spn, name="street_count")
    LOGGER.info(
        f"Graph: {osmnx_rd.number_of_nodes()} nodes, {osmnx_rd.number_of_edges()} edges"
    )
    return _osmnx_graph_to_network(osmnx_rd, params)


def _has_allowed_highway(highway_value, allowed_highways):
    """Return True if a highway field contains any allowed class."""
    if highway_value is None:
        return False

    # Highway can be a scalar string or a list-like collection depending on source.
    if isinstance(highway_value, (list, tuple, set, np.ndarray)):
        values = highway_value
    else:
        values = [highway_value]

    for value in values:
        text = str(value)
        for allowed in allowed_highways:
            if allowed in text:
                return True
    return False


def road_prep_osm_hybrid(reg_shape, **params):
    """Hybrid approach: fast PBF extraction + OSMnx simplification.

    Combines the speed of local PBF file extraction with the quality of
    OSMnx's network simplification algorithm.

    Parameters:
        reg_shape: region polygon
        path_dump: path to country PBF file
        rd_flt: road filter level (0=motorway, ..., 6=residential)
        len_splt: threshold for splitting long edges (meters)

    Returns:
        Network object with simplified topology
    """
    # Step 1: Extract roads from local PBF file (fast, no API calls)
    LOGGER.info("Extracting roads from PBF file...")
    gdf_roads = osm_flex.extract.extract_cis(params["path_dump"], "road")
    gdf_roads = gdf_roads[gdf_roads.geometry.type == "LineString"]
    gdf_roads = gdf_roads[["osm_id", "highway", "geometry"]]

    # Step 2: Apply highway-class filter
    rd_flt = params.get("rd_flt")
    if rd_flt is not None:
        allowed_highways = RD_FLT_CHOICES[: int(rd_flt) + 1]
        gdf_roads = gdf_roads[
            gdf_roads["highway"].apply(
                lambda value: _has_allowed_highway(value, allowed_highways)
            )
        ]
        LOGGER.info(
            f"Filtered to {len(gdf_roads)} roads with highway classes: {allowed_highways}"
        )

    # Step 3: Crop to region of interest
    gdf_roads = crop_gdf_shape(gdf_roads, reg_shape)
    LOGGER.info(f"Cropped to region: {len(gdf_roads)} road segments")

    # Step 4: Build NetworkX graph from GeoDataFrame
    LOGGER.info("Building NetworkX graph...")
    # need to reproject to get correct lengths first
    init_crs = gdf_roads.crs
    repro_crs = params.get("repro_crs", "EPSG:3857")  # or country UTM
    gdf_roads = gdf_roads.to_crs(repro_crs)

    osmnx_rd = mom.gdf_to_nx(
        gdf_roads, approach="primal", length="length", directed=True
    )  # _gdf_roads_to_nx_graph(gdf_roads)
    # Preserve CRS on the graph so downstream functions (splitting, reconnect, export) stay unit-consistent
    osmnx_rd.graph["crs"] = gdf_roads.crs
    LOGGER.info(
        f"Created graph with {osmnx_rd.number_of_nodes()} nodes and {osmnx_rd.number_of_edges()} edges"
    )

    # Step 5: Apply OSMnx simplification (compatible with momepy-generated graphs)
    LOGGER.info("Simplifying network with OSMnx...")
    osmnx_rd_simp = ox.simplify_graph(osmnx_rd)
    LOGGER.info(
        f"Simplified to {osmnx_rd_simp.number_of_nodes()} nodes and {osmnx_rd_simp.number_of_edges()} edges"
    )

    # Step 5b: Reconnect disjoint components created during extraction/conversion
    n_clusters_before = len(list(nx.weakly_connected_components(osmnx_rd_simp)))
    LOGGER.info(f"Before reconnection: {n_clusters_before} separate clusters")
    if params.get("link_clusters", True):
        osmnx_rd_simp = _reconnect_disjoint_components(osmnx_rd_simp)

        n_clusters_after = len(list(nx.weakly_connected_components(osmnx_rd_simp)))
        LOGGER.info(
            f"After cluster merging: {n_clusters_after} cluster(s), "
            f"{osmnx_rd_simp.number_of_nodes()} nodes and {osmnx_rd_simp.number_of_edges()} edges"
        )

    # Step 6: Split long edges if needed
    if params.get("len_splt") is not None:
        LOGGER.info(f"Splitting edges longer than {params['len_splt']}m...")
        osmnx_rd_simp = split_long_edges_connected(osmnx_rd_simp, params["len_splt"])

    # Step 7: Convert NetworkX graph to Network object (via igraph)
    LOGGER.info("Converting to Network object...")
    ig_rd_simp = ig.Graph.from_networkx(osmnx_rd_simp)
    nodes, edges = ig_to_nodes_edges(ig_rd_simp, repro_crs)

    network = Network(nodes=nodes, edges=edges)
    network = ordered_network(network)
    network = add_attributes(network, {"ci_type": "road"})

    # Reproject network back to original CRS
    network = Network.reproject(network, init_crs)

    # Check clusters in final network
    try:
        # Build igraph from the final network edges
        edges_list = network.edges[["from_id", "to_id"]].values.tolist()
        G_final = nx.MultiDiGraph()
        G_final.add_nodes_from(network.nodes["id"].unique())
        for from_id, to_id in edges_list:
            G_final.add_edge(from_id, to_id)
        n_clusters_final = len(list(nx.weakly_connected_components(G_final)))
        LOGGER.info(f"Final network clusters: {n_clusters_final}")
    except Exception as e:
        LOGGER.warning(f"Could not count final clusters: {e}")

    LOGGER.info(
        f"Final network: {network.nodes.shape[0]} nodes, {network.edges.shape[0]} edges"
    )
    return network


def road_prep_osm(reg_shape, **params):
    gdf_roads = osm_flex.extract.extract_cis(params["path_dump"], "road")
    gdf_roads = gdf_roads[gdf_roads.geometry.type == "LineString"]
    gdf_roads = gdf_roads[["osm_id", "highway", "geometry"]]

    # Optional highway-class filter (same meaning as rd_flt in OSMnx path).
    rd_flt = params.get("rd_flt")
    if rd_flt is not None:
        allowed_highways = RD_FLT_CHOICES[: int(rd_flt) + 1]
        gdf_roads = gdf_roads[
            gdf_roads["highway"].apply(
                lambda value: _has_allowed_highway(value, allowed_highways)
            )
        ]

    gdf_roads = crop_gdf_shape(gdf_roads, reg_shape)
    network = Network(edges=gdf_roads)
    network = simplified_network(network)
    if params.get("len_splt"):
        network = split_long_edges_gdf(network, params["len_splt"])
    network = ordered_network(network)
    network = add_attributes(network, {"ci_type": "road"})
    return network


def _sanitize_road_edges_gdf(gdf_roads, strict=False):
    """Normalize road edge geometries before converting to a network topology."""
    gdf_roads = gdf_roads.copy()

    # remove null/empty geometries early
    gdf_roads = gdf_roads[gdf_roads.geometry.notna()]
    gdf_roads = gdf_roads[~gdf_roads.geometry.is_empty]

    # explode multiline geometries and keep only linear features
    gdf_roads = gdf_roads.explode(index_parts=False).reset_index(drop=True)
    gdf_roads = gdf_roads[gdf_roads.geometry.geom_type == "LineString"]

    # remove zero-length segments that can create invalid topology nodes
    gdf_roads = gdf_roads[gdf_roads.geometry.length > 0]

    if strict:
        # deduplicate exact geometries to avoid duplicate edge traversals in merge step
        gdf_roads["_geom_wkb"] = gdf_roads.geometry.apply(lambda geom: geom.wkb)
        gdf_roads = gdf_roads.drop_duplicates(subset=["_geom_wkb"]).drop(
            columns=["_geom_wkb"]
        )

    return gdf_roads.reset_index(drop=True)


def road_prep_GRIP(reg_shape, **params):
    gdf = gpd.read_file(PATH_DATA_EXP / GRIP_ROADS_FN)
    gdf_cropped = gpd.clip(gdf, reg_shape)
    gdf_cropped = _sanitize_road_edges_gdf(gdf_cropped)
    network = Network(edges=gdf_cropped)
    try:
        network = simplified_network(network)
    except (IndexError, AttributeError) as exc:
        LOGGER.warning(
            "GRIP simplification failed (%s). Retrying with stricter geometry cleanup.",
            exc,
        )
        gdf_cropped = _sanitize_road_edges_gdf(gdf_cropped, strict=True)
        network = Network(edges=gdf_cropped)
        network = simplified_network(network)
    if params.get("len_splt"):
        network = split_long_edges_gdf(network, params["len_splt"])
    network = ordered_network(network)
    network = add_attributes(network, {"ci_type": "road"})
    return network


# General infra from OSM
def ci_prep_osm(ci_type, **params):
    gdf_osm = osm_flex.extract.extract_cis(params["path_dump"], ci_type)
    gdf_osm["geometry"] = gdf_osm.geometry.apply(lambda geom: geom.centroid)
    gdf_osm = gdf_osm[["name", "geometry"]]
    return gdf_osm


## Healthcare
def health_prep_pub(**params):
    hc_pub_df = pd.read_excel(PATH_DATA_EXP / HEALTHCARE_PUB_FN)
    hc_pub_df["geometry"] = hc_pub_df.apply(
        lambda row: Point(row["Long"], row["Lat"]), axis=1
    )
    hc_pub_df = gpd.GeoDataFrame(hc_pub_df, geometry="geometry")
    hc_pub_df = hc_pub_df.set_crs(epsg=4326)
    gdf_health = hc_pub_df[["Facility_n", "geometry"]]
    return gdf_health


def fetch_healthsitesio_facilities(
    country, api_key, output="geojson", flat_properties=True
):
    """Fetch all healthcare facilities for a country from healthsites.io API,
    handling pagination automatically.

    Parameters
    ----------
    country : str
        Country name to filter facilities.
    api_key : str
        API key for healthsites.io.
    output : str
        Output format ('json', 'geojson', 'xml'). Default 'geojson'.
    flat_properties : bool
        If True, flatten nested properties. Default True.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame containing all healthcare facilities for the specified country.
    """
    all_features = []
    page = 1

    while True:
        params = {
            "api-key": api_key,
            "page": page,
            "country": country,
            "output": output,
            "flat-properties": str(flat_properties).lower(),
        }

        response = requests.get(HEALTHSITES_URL, params=params)
        response.raise_for_status()
        data = response.json()

        # GeoJSON format returns features in a FeatureCollection
        if output == "geojson":
            features = data.get("features", [])
            if not features:
                break
            all_features.extend(features)
            print(
                f"Page {page}: fetched {len(features)} facilities (total: {len(all_features)})"
            )
        else:
            # JSON format returns a list directly or paginated results
            results = data if isinstance(data, list) else data.get("results", [])
            if not results:
                break
            all_features.extend(results)
            print(
                f"Page {page}: fetched {len(results)} facilities (total: {len(all_features)})"
            )

        # Check if there are more pages
        if output == "geojson" and len(features) < 100:
            break  # Last page (default page size is ~100)
        elif output != "geojson" and isinstance(data, dict) and not data.get("next"):
            break

        page += 1

    print(f"\nTotal facilities fetched: {len(all_features)}")
    return gpd.GeoDataFrame.from_features(all_features, crs="EPSG:4326")


def replace_polygon_with_centroid(gdf):
    """Replace polygon geometries with their centroids."""
    gdf["geometry"] = gdf.geometry.centroid
    return gdf


def healthcare_prep_hsio(**params):
    filename = f"healthsitesio_{params['country']}.parquet"
    if not Path(PATH_DATA_EXP / filename).is_file():
        gdf_hs = fetch_healthsitesio_facilities(params["country"], params["api_key"])
        gdf_hs = gdf_hs.set_geometry("geometry").set_crs(epsg=4326)
        gdf_hs = replace_polygon_with_centroid(gdf_hs)
        gdf_hs = gdf_hs[gdf_hs.geometry.type == "Point"]
        gdf_hs = gdf_hs[["osm_id", "amenity", "name", "geometry"]]
        gdf_hs.to_parquet(PATH_DATA_EXP / filename)
    else:
        gdf_hs = gpd.read_parquet(PATH_DATA_EXP / filename)
        gdf_hs = gdf_hs.set_geometry("geometry").set_crs(epsg=4326)
    return gdf_hs


ci_proc_funcs = {"road": road_prep, "healthcare": healthcare_prep, "people": pop_prep}

## Road
RD_FLT_CHOICES = [
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
]


def make_filter_from_id(lvl_id, cat_flt="highway", choices=None):
    if not choices:
        choices = RD_FLT_CHOICES
    joined_lvls = "|".join(choices[: lvl_id + 1])
    return f'["{cat_flt}"~"{joined_lvls}"]'


def _filter_graph_by_highway_class(G, rd_flt):
    """
    Post-filter a networkx graph to keep only roads up to a specified class level.

    Uses local Python filtering instead of server-side Overpass regex for speed.

    IMPORTANT: Edges with missing highway attributes are KEPT (not removed) to preserve
    network connectivity. Only edges with known highway classes outside the allowed range
    are removed.

    Parameters:
        G: osmnx MultiDiGraph
        rd_flt: int, road filter level (0=motorway, 1=trunk, ..., 6=residential)

    Returns:
        G: filtered graph with only roads up to and including the specified level
    """
    if rd_flt is None:
        return G

    allowed_roads = set(RD_FLT_CHOICES[: int(rd_flt) + 1])

    # Collect edges to remove
    edges_to_remove = []
    edges_with_none = 0

    for u, v, k, data in G.edges(keys=True, data=True):
        highway = data.get("highway")

        # CRITICAL: Keep edges with missing highway attribute
        # These are potentially important for network connectivity
        # They may just have incomplete OSM data
        if highway is None:
            edges_with_none += 1
            continue  # Don't remove - preserve connectivity

        # highway can be a list (multiple values) or string
        if isinstance(highway, (list, tuple)):
            highway_vals = [str(h).strip().lower() for h in highway]
        else:
            highway_vals = [str(highway).strip().lower()]

        # Normalize allowed roads for comparison
        allowed_roads_lower = {r.lower() for r in allowed_roads}

        # Keep edge only if at least one of its highway types is in allowed_roads
        if not any(h in allowed_roads_lower for h in highway_vals):
            edges_to_remove.append((u, v, k))

    # Log statistics
    total_edges = G.number_of_edges()
    removed_count = len(edges_to_remove)
    LOGGER.info(
        "Road filtering: removed %d/%d edges (%.1f%%), %d edges with missing highway attribute preserved",
        removed_count,
        total_edges,
        100 * removed_count / total_edges if total_edges > 0 else 0,
        edges_with_none,
    )

    # Remove edges not in allowed roads
    for u, v, k in edges_to_remove:
        G.remove_edge(u, v, k)

    # Remove isolated nodes created by edge removal
    isolated_before = len(list(nx.isolates(G)))
    G.remove_nodes_from(list(nx.isolates(G)))
    isolated_after = len(list(nx.isolates(G)))

    if isolated_before > 0:
        LOGGER.info("Removed %d isolated nodes after edge filtering", isolated_before)

    return G


def _reconnect_disjoint_components(G):
    """
    Reconnect disjoint components by iteratively linking the nearest nodes across components.

    Uses Euclidean distance on node x/y (assumed projected coordinates). If many components exist,
    it always connects the smallest component to the nearest node in all other components
    to reduce O(n^2) blow-up and converge quickly.
    """
    components = list(nx.weakly_connected_components(G))

    if len(components) <= 1:
        LOGGER.info("Network already fully connected (1 component)")
        return G

    LOGGER.info(f"Reconnecting {len(components)} disjoint components...")
    n_edges_before = G.number_of_edges()
    edge_key = max([k for _, _, k in G.edges(keys=True)], default=-1) + 1

    iteration = 0
    while len(components) > 1:
        iteration += 1

        # pick smallest component to attach to the rest (stabilizes convergence)
        components = sorted(components, key=len)
        smallest = components[0]
        others = components[1:]

        # collect coords for smallest
        coords_small = []
        nodes_small = []
        for n in smallest:
            data = G.nodes[n]
            if "x" in data and "y" in data:
                coords_small.append((data["x"], data["y"]))
                nodes_small.append(n)

        if not coords_small:
            LOGGER.warning("Smallest component lacks coordinates; aborting reconnect.")
            break

        best_dist = float("inf")
        best_nodes = None

        # search nearest pair between smallest and every node in other comps
        for comp in others:
            for n_other in comp:
                d_other = G.nodes[n_other]
                if "x" not in d_other or "y" not in d_other:
                    continue
                x2, y2 = d_other["x"], d_other["y"]
                for (x1, y1), n1 in zip(coords_small, nodes_small):
                    dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_nodes = (n1, n_other)

        if best_nodes is None:
            LOGGER.warning(
                "Could not find coordinates to connect components; aborting reconnect."
            )
            break

        u, v = best_nodes
        u_data = G.nodes[u]
        v_data = G.nodes[v]
        geom = LineString([(u_data["x"], u_data["y"]), (v_data["x"], v_data["y"])])
        dist = best_dist

        G.add_edge(
            u,
            v,
            key=edge_key,
            length=dist,
            geometry=geom,
            original_id="reconnect_component",
        )
        edge_key += 1

        # LOGGER.info(
        #    f"  Iteration {iteration}: connected components via nodes {u}->{v} (dist {best_dist:.6f}°)"
        # )

        components = list(nx.weakly_connected_components(G))

        # safety valve to avoid infinite loops
        if iteration > 10_000:
            LOGGER.warning("Reconnect reached 10k iterations; stopping early.")
            break

    n_edges_after = G.number_of_edges()
    LOGGER.info(
        f"After reconnection: {len(components)} component(s), added {n_edges_after - n_edges_before} edges"
    )

    return G


def interpolate_coords(coords, num_segments):
    """
    Interpolates coordinates to split a line into a specified number of segments.

    Parameters:
        coords (list): List of (x, y) tuples representing the line geometry.
        num_segments (int): Number of segments to divide the line into.

    Returns:
        list: A list of interpolated coordinate lists for each segment.
    """
    line = LineString(coords)
    segment_length = line.length / num_segments
    interpolated_coords = []

    for i in range(num_segments):
        start = line.interpolate(i * segment_length)
        end = line.interpolate((i + 1) * segment_length)
        interpolated_coords.append([start, end])  # LineString([start, end])

    return interpolated_coords


def split_long_edges_connected(G, length_threshold, weight="length"):
    """
    Splits edges in a MultiDiGraph that exceed a given length threshold into smaller edges.
    Ensures the resulting graph is fully connected.
    """
    new_graph = nx.MultiDiGraph()

    # Add CRS
    new_graph.graph["crs"] = G.graph.get("crs", None)

    # Node and edge counters for unique IDs
    node_id = 0
    edge_id = 0
    no_coords = 0  # Counter for missing coords

    # Map old node IDs to new node IDs
    node_id_map = {}

    # Copy nodes from the original graph
    for node, data in G.nodes(data=True):
        node_id_map[node] = node_id  # Assign a new sequential ID
        new_graph.add_node(node_id, **data, original_id=node)
        node_id += 1

    # Iterate over edges and split if necessary
    for u, v, key, data in G.edges(keys=True, data=True):
        length = data.get(weight, None)  # Default weight is None if not provided
        geometry = data.get("geometry", None)  # Optional geometry
        highway = data.get("highway", None)

        if length > length_threshold and highway != "highway":
            # Calculate the number of segments
            num_segments = int(np.ceil(length / length_threshold))
            segment_length = length / num_segments  # This might be approximate!

            # Interpolate new nodes (only works if geometry is a line)
            if geometry and hasattr(geometry, "coords"):
                coords = list(geometry.coords)
                new_coords = interpolate_coords(coords, num_segments)
            else:
                no_coords += 1
                # continue
                ## Approximate geometry based on node positions
                start_node = new_graph.nodes[node_id_map[u]]
                end_node = new_graph.nodes[node_id_map[v]]
                start_point = Point(start_node["x"], start_node["y"])
                end_point = Point(end_node["x"], end_node["y"])
                line = LineString([start_point, end_point])
                new_coords = interpolate_coords(list(line.coords), num_segments)

            # Create new intermediate nodes and edges
            prev_node = node_id_map[
                u
            ]  # Start with the source node of the original edge
            for i in range(1, num_segments):
                coords_midpoint_seg = Point(
                    new_coords[i - 1][1]
                )  # Endpoint of the interpolated segment
                coords_line_seg = LineString(new_coords[i - 1])

                # Create a new intermediate node with a unique ID
                new_node = node_id  # ID of the last updated node
                new_graph.add_node(
                    new_node,
                    x=coords_midpoint_seg.x,
                    y=coords_midpoint_seg.y,
                    original_id=f"{u}_{v}_split_{key}_{i}",
                )
                node_id += 1

                # Add edge with split length
                edge_data = data.copy()
                edge_data["original_id"] = f"{key}_part_{i}"
                new_graph.add_edge(
                    prev_node,
                    new_node,
                    key=edge_id,
                    **edge_data,
                )
                new_graph.edges[prev_node, new_node, edge_id][
                    "geometry"
                ] = coords_line_seg  # Overwrite original geometry
                new_graph.edges[prev_node, new_node, edge_id]["length"] = segment_length
                prev_node = new_node
                edge_id += 1

            # Add the last segment connecting to the original endpoint
            edge_data = data.copy()
            edge_data["original_id"] = f"{key}_part_{num_segments}"
            new_graph.add_edge(
                prev_node,
                node_id_map[v],
                key=edge_id,
                **edge_data,
            )
            new_graph.edges[prev_node, node_id_map[v], edge_id]["geometry"] = (
                LineString(new_coords[-1])
            )  # Overwrite geometry
            new_graph.edges[prev_node, node_id_map[v], edge_id][
                "length"
            ] = segment_length
            edge_id += 1
        else:
            # Edge length is within the threshold, copy as-is
            edge_data = data.copy()
            edge_data["original_id"] = key
            new_graph.add_edge(
                node_id_map[u],
                node_id_map[v],
                key=edge_id,
                **edge_data,
            )
            edge_id += 1

    ## Check connectivity and fix disjoint components if needed
    # components = list(nx.weakly_connected_components(new_graph))
    # if len(components) > 1:
    #    print(
    #        f"Warning: Graph has {len(components)} disjoint components. Connecting them."
    #    )
    #    for i in range(1, len(components)):
    #        # Connect disjoint components arbitrarily (e.g., first node of one to the first node of the next)
    #        comp1 = list(components[i - 1])
    #        comp2 = list(components[i])
    #        new_graph.add_edge(
    #            comp1[0],
    #            comp2[0],
    #            key=edge_id,
    #            length=0,
    #            geometry=LineString(),  # Dummy edge
    #            original_id="added_to_connect",
    #        )
    #        edge_id += 1

    print("Missing coords:", str(no_coords))
    return new_graph


def split_long_edges_gdf(network, length_threshold):
    """Split long edges in a Network, creating intermediate nodes at split points.

    Unlike ``split_long_edges_connected`` which operates on NetworkX graphs
    (used by ``road_prep_osmnx``), this function works directly on
    a Network object and can be used by any road prep function
    (``road_prep_osm``, ``road_prep_GRIP``, etc.).

    Parameters
    ----------
    network : Network
        Network object with edges (having ``from_id``, ``to_id``, ``geometry``,
        ``distance``) and nodes (having ``id``, ``geometry``).
    length_threshold : float
        Maximum allowed edge length in meters.

    Returns
    -------
    Network
        Network with long edges split into shorter segments and new
        intermediate nodes added at split points.
    """
    gdf_edges = network.edges.copy()
    gdf_nodes = network.nodes.copy()

    # Compute edge lengths in meters using an appropriate UTM projection
    utm_crs = gdf_edges.estimate_utm_crs()
    lengths_m = gdf_edges.to_crs(utm_crs).geometry.length

    next_node_id = int(gdf_nodes["id"].max()) + 1 if not gdf_nodes.empty else 0
    keep_edge_indices = []
    new_edge_rows = []
    new_node_rows = []

    # Get set of existing node columns (excluding 'id' and 'geometry' which are set explicitly)
    node_extra_cols = [c for c in gdf_nodes.columns if c not in ("id", "geometry")]

    for i, (idx, row) in enumerate(gdf_edges.iterrows()):
        geom = row.geometry
        edge_length_m = lengths_m.iloc[i]

        if geom is None or geom.is_empty or edge_length_m <= length_threshold:
            keep_edge_indices.append(idx)
            continue

        # Split the edge into segments
        num_segments = int(np.ceil(edge_length_m / length_threshold))
        total_length = geom.length  # in CRS units (degrees) for interpolation
        seg_length = total_length / num_segments
        seg_distance_m = edge_length_m / num_segments

        prev_node_id = row["from_id"]

        for j in range(num_segments):
            start_frac = j * seg_length
            end_frac = min((j + 1) * seg_length, total_length)
            seg_geom = substring(geom, start_frac, end_frac)

            # Determine target node: create intermediate node or use original endpoint
            if j < num_segments - 1:
                split_point = geom.interpolate(end_frac)
                new_node = {"id": next_node_id, "geometry": split_point}
                # Carry over extra columns with neutral defaults
                for col in node_extra_cols:
                    new_node[col] = None
                new_node_rows.append(new_node)
                target_node_id = next_node_id
                next_node_id += 1
            else:
                target_node_id = row["to_id"]

            # Build new edge row
            new_edge = row.copy()
            new_edge["geometry"] = seg_geom
            new_edge["from_id"] = prev_node_id
            new_edge["to_id"] = target_node_id
            if "distance" in gdf_edges.columns:
                new_edge["distance"] = seg_distance_m
            if "length" in gdf_edges.columns:
                new_edge["length"] = seg_distance_m
            new_edge_rows.append(new_edge)

            prev_node_id = target_node_id

    # Assemble result edges
    edge_parts = [gdf_edges.loc[keep_edge_indices]]
    if new_edge_rows:
        edge_parts.append(gpd.GeoDataFrame(new_edge_rows, crs=gdf_edges.crs))
    gdf_edges_out = pd.concat(edge_parts, ignore_index=True)

    # Assemble result nodes
    if new_node_rows:
        gdf_new_nodes = gpd.GeoDataFrame(
            new_node_rows, crs=gdf_nodes.crs if gdf_nodes.crs else gdf_edges.crs
        )
        gdf_nodes_out = pd.concat([gdf_nodes, gdf_new_nodes], ignore_index=True)
    else:
        gdf_nodes_out = gdf_nodes

    # Reset edge ids
    gdf_edges_out["id"] = range(len(gdf_edges_out))

    LOGGER.info(
        f"Split edges: {len(gdf_edges)} -> {len(gdf_edges_out)}, "
        f"nodes: {len(gdf_nodes)} -> {len(gdf_nodes_out)} "
        f"(threshold: {length_threshold}m)"
    )
    return Network(edges=gdf_edges_out, nodes=gdf_nodes_out)


def find_list(cell):
    if isinstance(cell, list):
        return True
    else:
        return False


def replace_multiple_highways(cell):
    if ("unclassified" in cell) and len(cell) > 1:
        cell.remove("unclassified")
    return cell[0]


def flatten_multiline(gdf):
    # get rid of lists in gdf
    for col in gdf.columns:
        list_idx = gdf[col].apply(find_list)
        if len(list_idx) > 0:
            if col == "highway":
                gdf.loc[list_idx, col] = gdf.loc[list_idx, col].apply(
                    replace_multiple_highways
                )
            else:
                gdf.loc[list_idx, col] = gdf.loc[list_idx, col].apply(lambda x: x[0])
    return gdf


def nx_to_igraph(nx_graph):
    ## TO DO check from_networkx igraph function
    nx_graph = ox.convert.to_digraph(nx_graph, weight="length")  # convert to DiGraph
    osmids = list(nx_graph.nodes)
    nx_graph = nx.relabel.convert_node_labels_to_integers(nx_graph)

    # give each node its original osmid as attribute since we relabeled them
    osmid_values = {k: v for k, v in zip(nx_graph.nodes, osmids)}
    nx.set_node_attributes(nx_graph, osmid_values, "osmid")

    G_ig = ig.Graph(directed=True)
    G_ig.add_vertices(nx_graph.nodes)
    G_ig.add_edges(nx_graph.edges())
    G_ig.vs["osmid"] = osmids
    unique_attrs = set(
        key for _, _, attrs in nx_graph.edges(data=True) for key in attrs
    )
    for attr in unique_attrs:
        G_ig.es[attr] = list(nx.get_edge_attributes(nx_graph, attr).values())

    return G_ig


def extract_name_col(nodes):
    return pd.concat(
        [
            nodes.drop(columns=["name"]),
            nodes["name"].apply(pd.Series).drop(columns=["osmid"]),
        ],
        axis=1,
    )


def add_geometry(nodes):
    nodes["geometry"] = nodes.apply(lambda row: Point(row["x"], row["y"]), axis=1)
    return nodes


def ig_to_nodes_edges(graph, crs):
    """
    transform a ig_graph object to a Network object
    """
    edges = gpd.GeoDataFrame(
        graph.get_edge_dataframe().rename(
            {"source": "from_id", "target": "to_id"}, axis=1
        ),
        geometry="geometry",
        crs=crs,
    )

    # get rid of lists in edges
    edges = flatten_multiline(edges)

    # remove lines where no edge geometries
    # edges = edges[edges.geometry.apply(lambda x: not x is None)]

    # add missing geometries in edges
    edges["geometry"] = edges.apply(
        lambda row: LineString(
            [
                Point(graph.vs[row["from_id"]]["x"], graph.vs[row["from_id"]]["y"]),
                Point(graph.vs[row["to_id"]]["x"], graph.vs[row["to_id"]]["y"]),
            ]
        ),
        axis=1,
    )

    nodes = graph.get_vertex_dataframe()
    # nodes = extract_name_col(nodes) #extract_name_col(nodes) or nodes.rename({'_nx_name': 'osmid'})
    nodes = add_geometry(nodes)

    if "id" in nodes.columns:
        nodes.pop("id")
    nodes = gpd.GeoDataFrame(
        nodes.reset_index().rename({"vertex ID": "id"}, axis=1),
        geometry="geometry",
        crs=crs,
    )

    # rename "length" to distance
    edges = edges.rename(columns={"length": "distance"})

    # Build column list dynamically - some edge attributes may be missing after graph consolidation
    edge_cols = ["from_id", "to_id", "geometry", "distance"]
    # Only include optional columns if they exist
    for col in ["highway", "osmid"]:
        if col in edges.columns:
            edge_cols.insert(2, col)  # Insert after from_id, to_id

    # get rid of useless vars that potentially yield an ValueError: iterable must yield numbers in subgraph.distances
    nodes = nodes[["id", "geometry"]]
    edges = edges[edge_cols]

    return nodes, edges


## Network functions
# def make_ordered_network(nodes, ci_type, edges=gpd.GeoDataFrame()):
#    """Wrapper function to make an ordered network."""
#    network = Network(nodes=nodes, edges=edges)
#    if ci_type != 'road':
#        network = simplified_network(network)
#    network = ordered_network(network, {'ci_type':ci_type})
#    return network
