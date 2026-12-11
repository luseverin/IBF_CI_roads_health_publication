# plots
import itertools
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import cartopy.crs as ccrs
import xarray as xr
from matplotlib.colors import LogNorm, BoundaryNorm, ListedColormap, LogNorm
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
from cartopy.crs import epsg as ccrs_epsg
from pyproj import CRS as pyprojCRS

from cycler import cycler
from matplotlib_scalebar.scalebar import ScaleBar
from src.data import *
from src.utils import *
from src.plot_utils import *
from src.impact_analysis import *


def add_mask_flood(
    ds_flood,
    axes=None,
    fig=None,
    flood_thresh=1,
    plot_mask=False,
    savename=None,
    cbar_ax=None,
    cbar_kwargs=None,
    **kwargs,
):
    """Plot flood depth and place its colourbar without resizing the map axis.

    Pass a dedicated ``cbar_ax`` (for example from a ``GridSpec``) when the
    figure also contains legends or other decorations.  This keeps the main
    map axis independent of the colourbar layout.
    """
    if cbar_kwargs is None:
        cbar_kwargs = {}
    if kwargs.get("vmax"):
        vmax = kwargs.pop("vmax")
    else:
        vmax = ds_flood.max().values
    if kwargs.get("vmin"):
        vmin = kwargs.pop("vmin")
    else:
        vmin = ds_flood.min().values
    if kwargs.get("projection"):
        projection = kwargs.pop("projection")
    else:
        projection = ccrs.PlateCarree()
    if kwargs.get("alpha"):
        alpha = kwargs.pop("alpha")
    else:
        alpha = 0.6
    if kwargs.get("cmap"):
        cmap = kwargs.pop("cmap")
    else:
        if plot_mask:
            cmap = ListedColormap(["white", "grey"])
        else:
            cmap = plt.cm.viridis  # Choose a colormap
    if kwargs.get("add_colorbar"):
        add_colorbar = kwargs.pop("add_colorbar")
    else:
        add_colorbar = False
    if isinstance(axes, type(None)) or isinstance(fig, type(None)):
        fig, axes = plt.subplots(
            1,
            1,
            subplot_kw={
                "projection": projection
            },  # Use PlateCarree for geographic coordinates
        )

    # Plot the data
    ds_mask = ds_flood >= flood_thresh
    if plot_mask:
        # Keep non-flooded pixels transparent on the map, but retain a
        # discrete 0/1 scale so the colourbar represents both classes.
        mask_data = ds_mask.astype(np.int8).where(ds_mask)
        mask_cmap = plt.get_cmap(cmap, 2) if isinstance(cmap, str) else cmap
        mask_norm = BoundaryNorm([-0.5, 0.5, 1.5], mask_cmap.N)

    if isinstance(axes, np.ndarray):
        for ax in axes:
            if plot_mask:
                h = mask_data.plot(
                    ax=ax,
                    cmap=mask_cmap,
                    norm=mask_norm,
                    alpha=alpha,
                    transform=projection,
                    add_colorbar=add_colorbar,  # Specify the data CR
                )
            else:
                h = ds_flood.where(ds_mask).plot(
                    vmin=flood_thresh,
                    vmax=vmax,
                    ax=ax,
                    cmap=cmap,
                    alpha=alpha,
                    transform=projection,
                    add_colorbar=add_colorbar,  # Specify the data CRS
                )
    else:
        if plot_mask:
            h = mask_data.plot(
                ax=axes,
                cmap=mask_cmap,
                norm=mask_norm,
                alpha=alpha,
                transform=projection,
                add_colorbar=add_colorbar,
            )
        else:
            h = ds_flood.where(ds_mask).plot(
                vmin=flood_thresh,
                vmax=vmax,
                ax=axes,
                cmap=cmap,
                alpha=alpha,
                transform=projection,
                add_colorbar=add_colorbar,  # Specify the data CRS
            )
    if isinstance(axes, np.ndarray):
        [ax.set_title("") for ax in axes]
    else:
        axes.set_title("")

    cbar_options = {"orientation": "horizontal", **cbar_kwargs}
    if cbar_ax is None:
        cbar = fig.colorbar(h, ax=axes, shrink=0.55, **cbar_options)
    else:
        cbar = fig.colorbar(h, cax=cbar_ax, **cbar_options)
    if plot_mask:
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Below threshold", f"Flooded (≥ {flood_thresh} m)"])
        cbar.set_label("Flood extent")
    else:
        cbar.set_label("Flood Depth (m)")  # fontsize=15
    if savename is not None:
        fig.savefig(PATH_FIGS / (savename + ".png"), bbox_inches="tight")
    return fig, axes


def plot_nw_field(network, ci_type, field, crs=PLOT_CRS):
    """Plot specific field from network"""
    if not crs:
        crs = network.nodes.crs
    nodes = network.nodes.to_crs(crs)
    edges = network.edges.to_crs(crs)
    if crs == "EPSG:4326":
        projection = ccrs.PlateCarree()
    elif crs == "EPSG:3857":
        projection = ccrs.Mercator()
    else:
        raise ValueError("crs not supported")

    if ci_type == "road":
        gdf = edges.where(edges.ci_type == ci_type).dropna(how="all")
    else:
        gdf = nodes.where(nodes.ci_type == ci_type).dropna(how="all")

        # Load your data
    # gdf[field] = gdf[field].astype(float)  # Ensure distance is float
    # gdf[field] = gdf[field].replace(np.inf,np.nan)
    # gdf = gdf.dropna(subset=[field])  # Drop rows with missing distance values
    # gdf = gdf.dropna(subset=[field])  # Drop rows with missing distance values
    # Normalize distance values for color mapping
    # norm = Normalize(vmin=gdf["distance"].min(), vmax=gdf["distance"].max())
    # cmap = plt.cm.viridis  # Choose a colormap
    vmin = gdf[field].min()
    vmax = gdf[field].max()  # replace(np.inf,np.nan).dropna().max()

    # Plot the lines with a colorbar
    fig, ax = plt.subplots(
        1, 1, subplot_kw=dict(projection=projection), figsize=(10, 6)
    )

    # Plot each geometry with a corresponding color
    gdf.plot(
        ax=ax,
        column=field,  # Use 'distance' column for coloring
        cmap="viridis",  # Use the chosen colormap
        vmin=vmin,  # Minimum value of colormap
        vmax=vmax,  # Maximum value of colormap
        legend=True,  # Display legend (colorbar)
        legend_kwds={"label": field, "orientation": "horizontal"},  # Customize legend
    )

    format_plot(ax, edges.crs)

    return fig, ax


##Hazard
def plot_single_flood_extent(
    ds_flood, crs="WGS84", title="", savename=None, **plot_kwargs
):
    # Define your map projection
    fig, ax = plt.subplots(
        1,
        1,
        figsize=(10, 8),
        subplot_kw={
            "projection": ccrs.PlateCarree()
        },  # Use PlateCarree for geographic coordinates
    )
    # Plot the data
    h = ds_flood.where(ds_flood > 0).plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap="viridis",
        add_colorbar=False,
        **plot_kwargs,
    )

    # Add features to the map (optional)
    format_plot(ax, crs)

    # Manually add the colorbar
    cbar = fig.colorbar(h, ax=ax, orientation="horizontal", pad=0.08, aspect=50)
    cbar.set_label("Flood Depth (m)", fontsize=15)

    # format_plot(ax,crs)
    ax.set_title(title, fontsize=15, fontweight="bold")
    if savename is not None:
        fig.savefig(PATH_FIGS / (savename + ".png"), bbox_inches="tight", dpi=300)

    plt.show()
    return fig, ax
