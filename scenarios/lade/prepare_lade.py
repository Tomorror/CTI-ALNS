"""Build one fixed city layout and three paired ownership scenarios per date."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment

from study_io import ROOT, PROJECT, SOURCE, config_path, digest, read, seed, write
from facility_layout import load_roads, revise

QUOTAS = {'low': (45, 3, 2), 'medium': (30, 10, 10), 'high': (20, 15, 15)}


def city_rows(path, city):
    columns = ['order_id', 'city', 'ds', 'lng', 'lat', 'accept_time']
    rows = pd.read_csv(path, usecols=columns, dtype={'order_id': str, 'accept_time': str})
    date = pd.to_datetime(rows.accept_time.str[:5], format='%m-%d', errors='coerce')
    keep = ((rows.city == city) & (date.dt.month * 100 + date.dt.day == rows.ds)
            & rows.lng.between(-180, 180) & rows.lat.between(-90, 90))
    return rows.loc[keep].dropna(subset=['order_id']).drop_duplicates('order_id').copy()


def project(rows, config):
    calibration = rows[rows.ds // 100 == config['calibration_month']]
    lon, lat = calibration[['lng', 'lat']].median()
    crs = CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m')
    transformer = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    x, y = transformer.transform(rows.lng.to_numpy(), rows.lat.to_numpy())
    keep = np.maximum(np.abs(x), np.abs(y)) <= config['window_half_side_m']
    window = rows.loc[keep, ['order_id', 'ds']].copy()
    window['x'] = x[keep] / config['coordinate_unit_m']
    window['y'] = y[keep] / config['coordinate_unit_m']
    return window.sort_values('order_id'), [float(lon), float(lat)]


def node(name, xy, **fields):
    return dict(id=name, x=float(xy[0]), y=float(xy[1]), **fields)


def layout(window, config, city):
    rng = np.random.default_rng(seed(config, 'facilities', city))
    points = window.loc[window.ds // 100 == config['calibration_month'], ['x', 'y']].to_numpy()
    if len(points) > 6000:
        points = points[rng.choice(len(points), 6000, replace=False)]
    centers, _ = kmeans2(points, 3, iter=40, minit='++', missing='raise', seed=rng)
    centers = centers[np.lexsort((centers[:, 1], centers[:, 0]))]
    labels = np.argmin(np.linalg.norm(points[:, None] - centers, axis=2), axis=1)
    depots, stations, station_means = [], [], []
    offset = config['depot_offset_m'] / config['coordinate_unit_m']
    half = config['window_half_side_m'] / config['coordinate_unit_m']
    for i, center in enumerate(centers):
        lsp = f'LSP{i+1}'
        direction = center / max(np.linalg.norm(center), 1e-9)
        depots.append(node(f'D{i+1}', np.clip(center + offset * direction, -half, half), lsp=lsp))
        pair, _ = kmeans2(points[labels == i], 2, iter=40, minit='++', missing='raise', seed=rng)
        pair = pair[np.lexsort((pair[:, 1], pair[:, 0]))]
        station_means.append(pair.mean(axis=0))
        stations.extend(node(f'S{2*i+j+1}', xy, lsp=lsp, capacity=36) for j, xy in enumerate(pair))
    cps = []
    for a, b in combinations(station_means, 2):
        for fraction in (1/3, 2/3):
            cps.append(node(f'O{len(cps)+1}', a + fraction * (b-a)))
    sites = depots + stations + cps
    if len({(n['x'], n['y']) for n in sites}) != 15:
        raise ValueError(f'{city} has coincident facility locations')
    return dict(depots=depots, satellites=stations, collaboration_points=cps), centers


def choose_dates(window, config, city):
    counts = window.groupby('ds').size()
    selected = []
    for month in config['evaluation_months']:
        days = counts.index[(counts.index // 100 == month) & (counts >= config['orders_per_date'])]
        rng = np.random.default_rng(seed(config, 'calendar', city, month))
        for block in np.array_split(days.to_numpy(), config['dates_per_month']):
            if not len(block):
                raise ValueError(f'{city} month {month}: insufficient eligible dates')
            selected.append(int(rng.choice(block)))
    return selected


def overlap(points, owners):
    bandwidth = 20 / 3
    axis = np.linspace(-400/3, 400/3, 81)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    weights = np.exp(-np.sum((points[:, None] - grid)**2, axis=2) / (2 * bandwidth**2))
    density = np.stack([weights[owners == i].sum(axis=0) for i in range(3)])
    density /= density.sum(axis=1, keepdims=True)
    pairs = [float(np.minimum(density[i], density[j]).sum()) for i, j in combinations(range(3), 2)]
    return float(np.mean(pairs)), pairs


def scenarios(window, config, city, day, sites, centers):
    base = f'{city}_{day:04d}'
    rows = window[window.ds == day]
    rng = np.random.default_rng(seed(config, 'sampling', base))
    sample = rows.iloc[np.sort(rng.choice(len(rows), 150, replace=False))]
    points = sample[['x', 'y']].to_numpy()
    slots = np.repeat(centers, 50, axis=0)
    r, col = linear_sum_assignment(np.linalg.norm(points[:, None] - slots, axis=2))
    regions = np.empty(150, dtype=int)
    regions[r] = col // 50
    rng = np.random.default_rng(seed(config, 'ownership', base))
    ordered = [rng.permutation(np.flatnonzero(regions == i)) for i in range(3)]
    outputs = []
    for band, quota in QUOTAS.items():
        owners = np.empty(150, dtype=int)
        for i, indexes in enumerate(ordered):
            owners[indexes] = np.repeat([(i+j) % 3 for j in range(3)], quota)
        assert np.bincount(owners).tolist() == [50, 50, 50]
        score, pairs = overlap(points, owners)
        case = f'{base}_{band}'
        raw = dict(schema_version='1.0', instance_id=case,
                   geometry=dict(center=[0., 0.], radii=dict(R1_outer=100)),
                   costs=dict(distance_cost_per_unit=.3, first_echelon_vehicle_fixed_cost=100,
                              second_echelon_vehicle_fixed_cost=50),
                   capacities=dict(first_echelon_vehicle=75, second_echelon_vehicle=28),
                   nodes={**deepcopy(sites), 'customers': [
                       node(f'C{i+1:03d}', xy, lsp=f'LSP{owners[i]+1}', demand=1)
                       for i, xy in enumerate(points)]})
        path = ROOT / 'inputs' / f'{case}.json'
        write(path, raw)
        outputs.append(dict(case=case, base=base, city=city, day=day, band=band,
                            overlap=score, overlap_pairs=pairs, input=str(path.relative_to(ROOT)),
                            sha256=digest(path)))
    write(ROOT / 'private_input_mapping' / f'{base}.json',
          dict(source_order_ids=sample.order_id.tolist(), region=regions.tolist(),
               eligible_orders=len(rows), sample_seed=seed(config, 'sampling', base)))
    return outputs


def prepare():
    target = ROOT / 'frozen_manifest.json'
    if target.exists():
        raise FileExistsError('已有冻结实例清单。正式批次直接使用 run。')
    config = read(config_path())
    assert config['orders_per_date'] == 150
    assert config['coordinate_unit_m'] == config['reference_length_m'] == 100
    cases, cities = [], {}
    roads = load_roads()
    for code, name in config['cities'].items():
        path = SOURCE / f'delivery_{code}.csv'
        window, origin = project(city_rows(path, name), config)
        sites, centers = layout(window, config, code)
        sites = revise(sites, window, origin, config, roads[code])
        dates = choose_dates(window, config, code)
        cities[code] = dict(name=name, source=str(path.relative_to(PROJECT)), source_sha256=digest(path),
                            origin_lon_lat=origin, centers=centers.tolist(), facilities=sites,
                            calibration_orders=int((window.ds // 100 == config['calibration_month']).sum()),
                            dates=dates, window_orders=len(window))
        for day in dates:
            cases.extend(scenarios(window, config, code, day, sites, centers))
        print(name, 'dates:', dates, flush=True)
    assert len(cases) == 180 and len({c['base'] for c in cases}) == 60
    code = {path.name: digest(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    write(target, dict(config=config, cities=cities, cases=cases, code_hashes=code,
                       roads_sha256=digest(SOURCE / 'roads.csv')))


if __name__ == '__main__':
    prepare()
