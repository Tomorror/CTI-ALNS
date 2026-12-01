"""Choose simulated facility sites on roads near the calibration demand."""
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
import shapely

from study_io import SOURCE

CITY_NAMES = {'cq': '重庆', 'hz': '杭州', 'jl': '吉林', 'sh': '上海', 'yt': '烟台'}
ROAD_CLASSES = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'living_street', 'service'}


def load_roads():
    table = pd.read_csv(SOURCE / 'roads.csv', sep='\t', usecols=['city', 'fclass', 'geometry'])
    eligible = table[table.fclass.isin(ROAD_CLASSES)]
    points = {}
    for code, name in CITY_NAMES.items():
        lines = eligible.loc[eligible.city.str.contains(name, na=False), 'geometry']
        geometry = shapely.from_wkt(lines.to_numpy(), on_invalid='ignore')
        points[code] = shapely.get_coordinates(geometry)
    return points


def revise(sites, window, origin, config, roads):
    lon, lat = origin
    crs = CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m')
    transformer = Transformer.from_crs('EPSG:3857', crs, always_xy=True)
    x, y = transformer.transform(*roads.T)
    vertices = np.unique(np.column_stack((x, y)) / config['coordinate_unit_m'], axis=0)
    half = config['window_half_side_m'] / config['coordinate_unit_m']
    vertices = vertices[np.max(np.abs(vertices), axis=1) <= half]
    if not len(vertices):
        raise ValueError('No eligible road vertices in the city window')
    points = window.loc[window.ds // 100 == config['calibration_month'], ['x', 'y']].to_numpy()
    points = np.unique(points, axis=0)
    support = cKDTree(points).query(vertices, k=10)[0][:, -1]
    used = []

    def select(site, anchor, radius, demand_weight, separation):
        distance = np.linalg.norm(vertices - anchor, axis=1)
        allowed = distance <= radius
        for pos in used:
            allowed &= np.linalg.norm(vertices - pos, axis=1) >= separation
        if not np.any(allowed):
            raise ValueError(f"No road candidate for {site['id']} within {radius * 100:g} m")
        indices = np.flatnonzero(allowed)
        best = indices[np.argmin((distance + demand_weight * support)[indices])]
        xy = vertices[best]
        site.update(x=float(xy[0]), y=float(xy[1]))
        used.append(xy)

    for station in sites['satellites']:
        select(station, np.array([station['x'], station['y']]), 8, 1.5, 2)
    for depot in sites['depots']:
        pair = np.array([[s['x'], s['y']] for s in sites['satellites'] if s['lsp'] == depot['lsp']])
        select(depot, pair.mean(axis=0), 10, .5, 2)
    for cp in sites['collaboration_points']:
        select(cp, np.array([cp['x'], cp['y']]), 20, 3, 5)
    return sites
