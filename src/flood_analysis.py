
import geopandas as gpd
import xarray as xr
import shapely

from src.geo import *

def dataarray_to_geodataframe(array: xr.DataArray, CRS_WGS, threshold=0.0):
    flood_depth = array.squeeze()  # Must be 2D at this point
    df = flood_depth.to_dataframe().reset_index()
    name = array.name
    gdf = gpd.GeoDataFrame(
        df[name],
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=CRS_WGS,
    )
    return gdf[gdf[name] > threshold]


def total_area(gdf: gpd.GeoDataFrame, CRS_WGS, CRS_EA):
    # Buffer the flood points to squares of 15 arcsecond length in lat/lon direction
    return (
        gdf.to_crs(CRS_WGS)
        .geometry.buffer(15 * arcsec, cap_style=3)
        .to_crs(CRS_EA)
        .area.sum()
    )

def is_polygon(geo):
    return shapely.get_dimensions(geo) == 2


def flood_to_geodataframe(dataarray, admin2_shapefile, CRS_WGS, threshold=0.0):
    flood_depth = dataarray.squeeze()  # Must be 2D at this point
    df = flood_depth.to_dataframe().reset_index()
    name = dataarray.name
    gdf_flood = gpd.GeoDataFrame(
        df[name],
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=CRS_WGS,
    )

    gdf_flood = gdf_flood[gdf_flood[name] > threshold]
    return gdf_flood.sjoin(admin2_shapefile.to_crs(CRS_WGS))


def buffer_intersection_difference(
    flood: gpd.GeoDataFrame, data: gpd.GeoDataFrame, CRS_WGS, precision=15, buffer=True, to_crs=None
):
    # Buffer the flood points to pixels and set precision
    if buffer:
        flood = gpd.GeoSeries(
            shapely.set_precision(
                flood.to_crs(CRS_WGS).geometry.buffer(precision/2 * arcsec, cap_style=3), precision * arcsec
            ),
            crs=CRS_WGS,
        )
    else:
        flood = flood.geometry

    # CRS transform?
    if to_crs is not None:
        flood = flood.to_crs(to_crs)

    # Intersect with shapely
    data_u = data.geometry.to_crs(flood.crs).unary_union
    intersection_result = shapely.intersection(flood.unary_union, data_u)
    difference_result = shapely.difference(flood.unary_union, data_u)

    # Handle intersection and difference results
    intersection = gpd.GeoSeries(
        [geom for geom in intersection_result.geoms if is_polygon(geom)],
        crs=flood.crs,
    ) if hasattr(intersection_result, "geoms") else gpd.GeoSeries(
        [intersection_result] if is_polygon(intersection_result) else [], crs=flood.crs
    )

    difference = gpd.GeoSeries(
        [geom for geom in difference_result.geoms if is_polygon(geom)],
        crs=flood.crs,
    ) if hasattr(difference_result, "geoms") else gpd.GeoSeries(
        [difference_result] if is_polygon(difference_result) else [], crs=flood.crs
    )

    return flood, intersection, difference
