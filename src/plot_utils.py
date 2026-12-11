import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.lines as mlines
from matplotlib.legend_handler import HandlerTuple

import contextily as ctx
import tol_colors
from cycler import cycler
from matplotlib_scalebar.scalebar import ScaleBar
import cartopy.feature as cfeature
import cartopy.crs as ccrs
from dotenv import load_dotenv


# MATPLOTLIB
def cm_to_inch(cm):
    return cm * 0.3937007874


fig_width, fig_height = plt.rcParams["figure.figsize"]
figsize_ratio = fig_width / fig_height
FIG_WIDTH_ONE_COL = cm_to_inch(8.3)
FIG_WIDTH_TWO_COL = cm_to_inch(12)
FIG_HEIGHT = FIG_WIDTH_ONE_COL / figsize_ratio
FONT_SIZE = 5
ROAD_LINE_WIDTH = FONT_SIZE / 10
CI_MARKER_SIZE = FONT_SIZE * 5
PLOT_CRS = "EPSG:3857"  # Spherical mercator


rc = {
    "axes.titlesize": "medium",
    "axes.prop_cycle": cycler(color=tol_colors.tol_cset("bright")),
    "figure.dpi": 300,
    "figure.constrained_layout.use": True,
    "figure.figsize": (FIG_WIDTH_ONE_COL, FIG_HEIGHT),
    "font.family": "Arial",
    "font.size": FONT_SIZE,
}
plt.rcParams.update(rc)

# Set up Stadia maps (optional basemap; needs STADIA_API_KEY in .env, see README)
load_dotenv()
STADIA_API_KEY = os.getenv("STADIA_API_KEY", "")
toner_lite = ctx.providers.Stadia.StamenTonerLite(api_key=STADIA_API_KEY)
toner_labels = ctx.providers.Stadia.StamenTonerLabels(api_key=STADIA_API_KEY)
for provider in (toner_lite, toner_labels):
    provider["url"] = provider["url"] + "?api_key={api_key}"

# Define basemaps
BASEMAPS = {
    "stamen": {
        # "providers": (ctx.providers.Stamen.TonerLite, ctx.providers.Stamen.TonerLabels),
        "providers": (toner_lite, toner_labels),
        "attribution": "Map tiles by Stamen Design, under CC BY 3.0.\n© OpenStreetMap, distributed under the Open Data\nCommons Open Database License (ODbL) v1.0.",
    },
    "carto": {
        "providers": (
            ctx.providers.CartoDB.PositronNoLabels,
            ctx.providers.CartoDB.PositronOnlyLabels,
        ),
        "attribution": "© OpenStreetMap contributors © CARTO",
    },
    "osm": {
        "providers": (
            ctx.providers.OpenStreetMap.Mapnik,
            ctx.providers.OpenStreetMap.HOT,
        ),
        "attribution": "© OpenStreetMap contributors",  # "Map data: &copy; <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors, <a href=\"https://creativecommons.org/licenses/by-sa/2.0/\">CC-BY-SA</a>",
    },
}
PROVIDER_DEFAULT = "osm"

BASEMAP_DEFAULT = ctx.providers.OpenStreetMap.HOT
# cx.providers.Esri.WorldStreetMap"osm"

DEFAULT_BASEMAP_KWARGS = {
    "source": BASEMAP_DEFAULT,
    "attribution_size": rc["font.size"] / 2,
    "zoom": "auto",
    "alpha": 0.5,
}


# def add_basemap(ax, provider=PROVIDER_DEFAULT, zoom="auto", crs=PLOT_CRS):
#    ctx.add_basemap(
#        ax,
#        source=BASEMAPS[provider]["providers"][0],
#        crs=crs,
#        attribution=False,
#        zoom=zoom,
#        zorder=0,
#    )
#    ctx.add_basemap(
#        ax,
#        source=BASEMAPS[provider]["providers"][1],
#        crs=crs,
#        attribution=False,
#        zoom=zoom,
#        zorder=49,
#    )
rename_dict = {
    "total_population": "Total population",
    "directly_affected": "Directly affected",
    "road_access_loss": "Road access loss",
    "road_no_base_access": "Road no base access",
    "road_access_undisrupted": "Road access undisrupted",
    "road_infra_impact": "Road infrastructure impact",
    "road_infra_total": "Road infrastructure total",
    "healthcare_access_loss": "Healthcare access loss",
    "healthcare_no_base_access": "Healthcare no base access",
    "healthcare_access_undisrupted": "Healthcare access undisrupted",
    "healthcare_infra_impact": "Healthcare infrastructure impact",
    "healthcare_infra_total": "Healthcare infrastructure total",
    "indirectly_affected": "Indirectly affected",
    "total_affected": "Total affected",
}

impact_reports_dict = {
    "Abuhamad": {
        "2024-08-28": "Road\nclosures",
        "2024-08-06": "Displaced\nhouseholds",
    },
    "Tokar": {
        "2024-08-25": "Destroyed hospital\nand flooded roads",
    },
}


def add_impact_reports(impact_reports: dict, ax, ylim, xytext=(5, -10)):
    if impact_reports:
        for date_impact, report in impact_reports.items():
            ax.axvline(
                pd.to_datetime(date_impact), color="r", linestyle="-", linewidth=1
            )
            # ax.axhline(obs_impact, color="black", linestyle=":")
            ax.annotate(
                impact_reports.get(date_impact, "Impact") + "\n" + date_impact,
                xy=(
                    pd.to_datetime(date_impact),
                    0.85 * ylim,
                ),
                xytext=xytext,
                textcoords="offset points",
                ha="left",
                va="top",
                color="r",
                # fontsize=fontsize,
            )

    return ax


def add_basemap(ax, crs, kwargs=DEFAULT_BASEMAP_KWARGS):
    if kwargs["source"].name == "OpenStreetMap.HOT" and "attribution" not in kwargs:
        attribution = "(C) OpenStreetMap contributors,\nTiles style by Humanitarian OpenStreetMap Team hosted by OpenStreetMap France"
        # copy: updating in place would leak this attribution into
        # DEFAULT_BASEMAP_KWARGS and onto other tile sources
        kwargs = {**kwargs, "attribution": attribution}
    ctx.add_basemap(ax, crs=crs, **kwargs)


def add_attribution(obj, loc, provider=BASEMAP_DEFAULT):
    if isinstance(obj, Figure):
        ax = obj.axes[0]
    elif isinstance(obj, Axes):
        ax = obj
    else:
        raise RuntimeError("Cannot determine axes from object")

    x, ha = 0.01, "left"
    if "right" in loc:
        x, ha = 0.99, "right"

    y, va = 0.01, "bottom"
    if "top" in loc:
        y, va = 0.99, "top"

    ax.text(
        x,
        y,
        provider["attribution"],
        horizontalalignment=ha,
        verticalalignment=va,
        transform=ax.transAxes,
        fontsize=5,
        bbox=dict(boxstyle="Square, pad=0.12", color="white", alpha=0.8),
        zorder=50,
    )


def add_scalebar(ax, crs, loc="lower right"):
    """
    Add a scalebar to the plot.

    Parameters:
        ax (matplotlib.axis): Axis to add the scalebar.
        crs (pyproj.CRS): Coordinate Reference System of the data.
        loc (str): Location of the scalebar.
    """
    crs = ccrs.Projection(crs)
    if crs.is_geographic:
        raise ValueError(
            "ScaleBar is not accurate for geographic CRS. Transform your data to a projected CRS."
        )

    # Assume units are in meters for projected CRS
    scale_units = (
        "m" if crs.axis_info[0].unit_name == "metre" else crs.axis_info[0].unit_name
    )
    scale_value = (
        1 if scale_units == "m" else 1000
    )  # Convert meters to kilometers if needed

    bar = ScaleBar(scale_value, units=scale_units, location=loc, box_alpha=0.8)
    bar.set_zorder(50)
    ax.add_artist(bar)


def remove_ticks(ax):
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)


def set_margins(obj, margins=0.01):
    """Set margins for all axes in the object"""
    if isinstance(obj, Figure):
        axes = obj.axes
    elif isinstance(obj, Axes):
        axes = [obj]
    else:
        raise RuntimeError("Cannot determine axes from object")

    for ax in axes:
        ax.margins(margins)


def get_roadmask(gdf, roadtypes=[]):
    """
    don't plot road access links which were generated during network construction
    in road plots --> input: ci_network.edges
    """
    if len(roadtypes):
        mask = (
            (gdf.ci_type == "road")
            & (gdf.highway.isin(roadtypes))
            & (gdf.osm_id.notna())
        )
    else:
        mask = (gdf.ci_type == "road") & (gdf.osm_id.notna())

    return gdf[mask]


def get_extent(gdf):
    buffer_deg = 0.1
    sub_gdf = gdf[gdf.geometry.type == "Point"]
    return (
        min(sub_gdf.geometry.x) - buffer_deg,
        max(sub_gdf.geometry.x) + buffer_deg,
        min(sub_gdf.geometry.y) - buffer_deg,
        max(sub_gdf.geometry.y) + buffer_deg,
    )


service_dict = {
    "power": "actual_supply_power_line_people",
    "healthcare": "actual_supply_healthcare_people",
    "education": "actual_supply_education_people",
    "telecom": "actual_supply_celltower_people",
    "road": "actual_supply_road_people",
    "water": "actual_supply_wastewater_people",
    "people": "population distribution",
}


def format_plot(ax, crs):
    """formatting for all plots"""
    gl = ax.gridlines(draw_labels=False, dms=True)
    gl.xlabels_top = False
    gl.ylabels_left = False
    gl.xlines = False
    gl.ylines = False
    ax.legend(loc="upper left")
    add_scalebar(ax, crs)


def crop_flood_to_shape(
    ds_flood, flood_CRS, reg_shape, x_dim="longitude", y_dim="latitude"
):
    """Crop flood dataset to region shape"""
    # Select the subset of the dataset
    bounds = reg_shape.to_crs(flood_CRS).bounds
    ds_flood = ds_flood.sel(
        **{y_dim: slice(bounds[3], bounds[1]), x_dim: slice(bounds[0], bounds[2])}
    )
    return ds_flood


def reproject_xarray(da, src_CRS, trg_CRS, y_dim="latitude", x_dim="longitude"):
    """Reproject xarray dataset to specified CRS"""
    # Ensure spatial dims are last two (required by rioxarray)
    non_spatial = [d for d in da.dims if d not in (y_dim, x_dim)]
    da = da.transpose(*non_spatial, y_dim, x_dim)

    # Set spatial dimensions for rioxarray
    da = da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)
    da = da.rio.write_crs(src_CRS)
    dat = da.rio.reproject(trg_CRS)
    return dat
