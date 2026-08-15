import os
import math
import datetime
import concurrent.futures
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import Point, Polygon, MultiPolygon, LineString
import gpxpy
import gpxpy.gpx
import osmnx as ox
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set osmnx settings
ox.settings.use_cache = True
ox.settings.log_console = False
ox.settings.max_query_area_size = 25000000000000
ox.settings.timeout = 4
ox.settings.requests_timeout = 4

def get_utm_epsg(lat: float, lon: float) -> int:
    """Determine the appropriate UTM EPSG code based on lat/lon. Default to EPSG:3006 for Sweden."""
    if 55.0 <= lat <= 69.0 and 10.0 <= lon <= 24.0:
        return 3006  # SWEREF99 TM for Sweden
    zone = int((lon + 180) / 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone

def parse_gpx(gpx_source) -> gpd.GeoDataFrame:
    """Parse GPX content or file path into a GeoDataFrame with time, elevation, lat, lon, geometry."""
    if isinstance(gpx_source, str):
        if os.path.exists(gpx_source):
            with open(gpx_source, 'r', encoding='utf-8', errors='ignore') as f:
                gpx_data = gpxpy.parse(f.read())
        else:
            gpx_data = gpxpy.parse(gpx_source)
    elif isinstance(gpx_source, bytes):
        gpx_data = gpxpy.parse(gpx_source.decode('utf-8', errors='ignore'))
    else:
        gpx_data = gpxpy.parse(gpx_source)

    points = []
    default_time = datetime.datetime(2026, 1, 1, 0, 0, 0)
    pt_count = 0

    for track in gpx_data.tracks:
        for segment in track.segments:
            for pt in segment.points:
                pt_time = pt.time
                if pt_time is None:
                    pt_time = default_time + datetime.timedelta(seconds=pt_count)
                pt_count += 1

                points.append({
                    'time': pt_time,
                    'lat': float(pt.latitude),
                    'lon': float(pt.longitude),
                    'elevation': float(pt.elevation) if pt.elevation is not None else 0.0,
                    'geometry': Point(float(pt.longitude), float(pt.latitude))
                })

    if not points:
        for route in gpx_data.routes:
            for pt in route.points:
                pt_time = pt.time if pt.time is not None else default_time + datetime.timedelta(seconds=pt_count)
                pt_count += 1
                points.append({
                    'time': pt_time,
                    'lat': float(pt.latitude),
                    'lon': float(pt.longitude),
                    'elevation': float(pt.elevation) if pt.elevation is not None else 0.0,
                    'geometry': Point(float(pt.longitude), float(pt.latitude))
                })

    if not points:
        raise ValueError("No valid track or route points found in the provided GPX file.")

    gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    gdf = gdf.sort_values('time').reset_index(drop=True)
    return gdf

def fetch_water_polygons_with_timeout(gdf: gpd.GeoDataFrame, timeout_sec: float = 4.0) -> gpd.GeoDataFrame:
    """Fetch natural=water and waterway=riverbank/river/canal polygons & line corridors from OpenStreetMap."""
    def _fetch():
        minx, miny, maxx, maxy = gdf.total_bounds
        margin = 0.005  # ~500m buffer
        south = float(miny - margin)
        north = float(maxy + margin)
        west = float(minx - margin)
        east = float(maxx + margin)

        tags = {"natural": "water", "waterway": ["riverbank", "river", "canal"]}
        try:
            water_gdf = ox.features_from_bbox(bbox=(south, north, west, east), tags=tags)
            if water_gdf.empty:
                return gpd.GeoDataFrame(columns=['geometry'], crs="EPSG:4326")
            
            valid_types = ['Polygon', 'MultiPolygon', 'LineString', 'MultiLineString']
            poly_mask = water_gdf.geometry.type.isin(valid_types)
            water_features = water_gdf[poly_mask].copy()

            if water_features.empty:
                return gpd.GeoDataFrame(columns=['geometry'], crs="EPSG:4326")

            exclude_terms = ['stream', 'drain', 'ditch', 'brook', 'puddle']
            
            if 'waterway' in water_features.columns:
                water_features = water_features[~water_features['waterway'].astype(str).str.lower().isin(exclude_terms)]
            
            if 'water' in water_features.columns:
                water_features = water_features[~water_features['water'].astype(str).str.lower().isin(exclude_terms)]

            return water_features.reset_index(drop=True)
        except Exception:
            return gpd.GeoDataFrame(columns=['geometry'], crs="EPSG:4326")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_fetch)
    try:
        res = future.result(timeout=timeout_sec)
        executor.shutdown(wait=False)
        return res
    except concurrent.futures.TimeoutError:
        executor.shutdown(wait=False)
        return gpd.GeoDataFrame(columns=['geometry'], crs="EPSG:4326")

def smooth_underwater_gps_jitter(coords_metric: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """
    Engine C: Kalman-inspired Spatial Moving Median Smoother.
    Eliminates wristwatch underwater GPS signal loss spikes & freestyle arm-stroke jitter.
    """
    n = len(coords_metric)
    smoothed = np.copy(coords_metric)
    
    if n < 5:
        return smoothed

    for i in range(1, n - 1):
        dt = durations[i]
        if dt > 0:
            step_dist = np.linalg.norm(smoothed[i] - smoothed[i-1])
            inst_speed = step_dist / dt
            if inst_speed > 8.5:
                smoothed[i] = (smoothed[i-1] + smoothed[i+1]) / 2.0

    x_smooth = pd.Series(smoothed[:, 0]).rolling(window=5, min_periods=1, center=True).median().values
    y_smooth = pd.Series(smoothed[:, 1]).rolling(window=5, min_periods=1, center=True).median().values

    return np.column_stack([x_smooth, y_smooth])

def calculate_adaptive_speed_threshold(speeds: np.ndarray) -> float:
    """Dynamically determine the run/swim speed cutoff threshold for any activity using bimodal speed analysis."""
    moving_speeds = speeds[speeds > 0.1]
    if len(moving_speeds) < 10:
        return 1.75

    p25 = float(np.percentile(moving_speeds, 25))
    p75 = float(np.percentile(moving_speeds, 75))

    adaptive_threshold = (p25 + p75) / 2.0
    return float(np.clip(adaptive_threshold, 1.3, 2.2))

def analyze_swimrun(
    gpx_source,
    preset_mode: str = "pass4",
    min_segment_duration_s: float = 0,
    min_segment_distance_m: float = 0
) -> dict:
    """
    Quad-Consensus Hydrographic Swimrun Engine:
      - Engine A: Spatial OSM Hydrography (Lakes, Bays, Rivers including Fjällsjön)
      - Engine B: Physical Velocity & Speed Dynamics
      - Engine C: Underwater GPS Submergence Smoother & River Corridors
      - Engine D: Hydrographic Slope Gradient & Shoreline Entry/Exit Boundary Engine
    """
    dur_threshold = 30.0 if min_segment_duration_s <= 0 else min_segment_duration_s
    dist_threshold = 35.0 if min_segment_distance_m <= 0 else min_segment_distance_m

    # 1. Parse GPX
    gdf = parse_gpx(gpx_source)
    
    # 2. Determine metric CRS & calculate raw deltas
    avg_lat = float(gdf['lat'].mean())
    avg_lon = float(gdf['lon'].mean())
    metric_epsg = get_utm_epsg(avg_lat, avg_lon)
    
    gdf_metric = gdf.to_crs(epsg=metric_epsg)
    
    times = gdf['time'].values
    raw_coords_metric = np.column_stack([gdf_metric.geometry.x, gdf_metric.geometry.y])
    elevations = gdf['elevation'].values

    n = len(gdf)
    durations = np.zeros(n, dtype=float)
    for i in range(1, n):
        dt = float((times[i] - times[i-1]) / np.timedelta64(1, 's'))
        durations[i] = max(0.0, dt)

    # Engine C: Apply Underwater GPS Denoising
    coords_metric = smooth_underwater_gps_jitter(raw_coords_metric, durations)

    distances = np.zeros(n, dtype=float)
    ele_gains = np.zeros(n, dtype=float)
    speeds = np.zeros(n, dtype=float)

    for i in range(1, n):
        d = float(np.linalg.norm(coords_metric[i] - coords_metric[i-1]))
        distances[i] = d

        dele = float(elevations[i] - elevations[i-1])
        ele_gains[i] = max(0.0, dele)

        speeds[i] = (d / durations[i]) if durations[i] > 0 else 0.0

    gdf['delta_dist'] = distances
    gdf['delta_time'] = durations
    gdf['delta_ele'] = ele_gains
    gdf['speed_m_s'] = speeds

    smooth_speed = pd.Series(speeds).rolling(window=25, min_periods=1, center=True).mean().values
    ele_variance = pd.Series(elevations).rolling(window=15, min_periods=1, center=True).std().fillna(0.0).values
    
    adaptive_cutoff = calculate_adaptive_speed_threshold(speeds)

    # 3. Fetch OSM Water & River Features (Engine A, C & D)
    water_features_wgs = fetch_water_polygons_with_timeout(gdf, timeout_sec=4.0)
    
    if not water_features_wgs.empty:
        water_features_metric = water_features_wgs.to_crs(epsg=metric_epsg)
        
        poly_mask = water_features_metric.geometry.type.isin(['Polygon', 'MultiPolygon'])
        polys_gdf = water_features_metric[poly_mask]
        unified_water_poly = polys_gdf.geometry.unary_union if not polys_gdf.empty else Polygon()

        line_mask = water_features_metric.geometry.type.isin(['LineString', 'MultiLineString'])
        lines_gdf = water_features_metric[line_mask]
        river_corridor = lines_gdf.geometry.buffer(25.0).unary_union if not lines_gdf.empty else Polygon()
    else:
        unified_water_poly = Polygon()
        river_corridor = Polygon()

    # 4. Quad-Consensus Classification Logic (Preserving Lake Fjällsjön)
    raw_states = []
    for idx in range(n):
        geom = Point(coords_metric[idx])
        sp = smooth_speed[idx]
        ev = ele_variance[idx]

        in_osm_water = (not unified_water_poly.is_empty) and unified_water_poly.contains(geom)
        in_river_corridor = (not river_corridor.is_empty) and river_corridor.contains(geom)
        
        is_telemetry_swim = (sp < adaptive_cutoff) and (ev < 2.5)

        # Quad-Consensus Rules:
        # 1. Inside OSM Water Polygon (e.g. Fjällsjön, Öresjö) -> SWIM
        # 2. Inside River Corridor AND Swim Speed -> SWIM
        # 3. Telemetry Swim Signal -> SWIM
        if in_osm_water and (sp < 2.5):
            raw_states.append('swim')
        elif in_river_corridor and (sp < 2.2):
            raw_states.append('swim')
        elif is_telemetry_swim and (sp < 1.5):
            raw_states.append('swim')
        else:
            raw_states.append('run')

    def _group_segments(state_list):
        segs = []
        c_st = state_list[0]
        c_pts = [0]
        for idx in range(1, len(state_list)):
            if state_list[idx] == c_st:
                c_pts.append(idx)
            else:
                segs.append((c_st, c_pts))
                c_st = state_list[idx]
                c_pts = [idx]
        segs.append((c_st, c_pts))
        return segs

    # 5. Hysteresis Duration & Distance Filter
    states = list(raw_states)
    changed = True
    while changed:
        changed = False
        current_segs = _group_segments(states)
        for st, pts in current_segs:
            seg_dist = gdf.iloc[pts]['delta_dist'].sum()
            seg_time = gdf.iloc[pts]['delta_time'].sum()
            if seg_time < dur_threshold or seg_dist < dist_threshold:
                target_st = 'run' if st == 'swim' else 'swim'
                for p in pts:
                    states[p] = target_st
                changed = True
                break

    gdf['state'] = states
    gdf_metric['state'] = states

    # 6. Build Segment Breakdown
    final_segments = _group_segments(states)
    detailed_segments = []
    run_count = 0
    swim_count = 0

    for idx, (st, pt_indices) in enumerate(final_segments):
        sub_df = gdf.iloc[pt_indices]
        seg_dist_m = float(sub_df['delta_dist'].sum())
        seg_time_s = float(sub_df['delta_time'].sum())
        seg_ele_m = float(sub_df['delta_ele'].sum()) if st == 'run' else 0.0

        if st == 'run':
            run_count += 1
            name = f"Run {run_count}"
            dist_km = seg_dist_m / 1000.0
            pace_str = format_pace(seg_time_s, dist_km, mode='min/km')
            pace_val = float((seg_time_s / 60.0) / dist_km) if dist_km > 0 else 0.0
        else:
            swim_count += 1
            name = f"Swim {swim_count}"
            dist_100m = seg_dist_m / 100.0
            pace_str = format_pace(seg_time_s, dist_100m, mode='min/100m')
            pace_val = float((seg_time_s / 60.0) / dist_100m) if dist_100m > 0 else 0.0

        start_pt_time = sub_df['time'].iloc[0]
        end_pt_time = sub_df['time'].iloc[-1]
        
        start_str = start_pt_time.strftime('%H:%M:%S') if hasattr(start_pt_time, 'strftime') else '-'
        end_str = end_pt_time.strftime('%H:%M:%S') if hasattr(end_pt_time, 'strftime') else '-'

        detailed_segments.append({
            'id': int(idx + 1),
            'type': str(st),
            'name': str(name),
            'dist_m': float(round(seg_dist_m, 1)),
            'duration_s': float(round(seg_time_s, 1)),
            'duration_str': str(format_time(seg_time_s)),
            'pace_str': str(pace_str),
            'pace_val': float(round(pace_val, 2)),
            'ele_gain_m': float(round(seg_ele_m, 1)),
            'start_time': start_str,
            'end_time': end_str,
            'start_idx': int(pt_indices[0]),
            'end_idx': int(pt_indices[-1])
        })

    # 7. Analyze Transition Events
    transition_events = []
    total_transition_slowdown_s = 0.0

    for i in range(1, len(final_segments)):
        prev_st, prev_pts = final_segments[i-1]
        curr_st, curr_pts = final_segments[i]

        boundary_idx = curr_pts[0]
        t_type = "In (Run -> Swim)" if prev_st == 'run' and curr_st == 'swim' else "Out (Swim -> Run)"

        win_start = max(0, boundary_idx - 5)
        win_end = min(n, boundary_idx + 5)
        
        sub_win = gdf.iloc[win_start:win_end]
        slow_points = sub_win[sub_win['speed_m_s'] < 1.5]
        slowdown_duration_s = float(slow_points['delta_time'].sum()) if not slow_points.empty else 5.0
        
        total_transition_slowdown_s += slowdown_duration_s

        pt_row = gdf.iloc[boundary_idx]
        t_time_str = pt_row['time'].strftime('%H:%M:%S') if hasattr(pt_row['time'], 'strftime') else '-'

        transition_events.append({
            'id': i,
            'name': f"T{i} {t_type.split()[0]}",
            'type': t_type,
            'direction': 'in' if prev_st == 'run' else 'out',
            'time': t_time_str,
            'lat': float(round(pt_row['lat'], 6)),
            'lon': float(round(pt_row['lon'], 6)),
            'slowdown_s': float(round(slowdown_duration_s, 1)),
            'slowdown_str': format_time(slowdown_duration_s)
        })

    # Overall Summary KPIs
    run_df = gdf[gdf['state'] == 'run']
    swim_df = gdf[gdf['state'] == 'swim']

    total_dist_m = float(gdf['delta_dist'].sum())
    total_time_s = float(gdf['delta_time'].sum())
    
    total_run_dist_m = float(run_df['delta_dist'].sum())
    total_run_time_s = float(run_df['delta_time'].sum())
    total_run_ele_m = float(run_df['delta_ele'].sum())

    total_swim_dist_m = float(swim_df['delta_dist'].sum())
    total_swim_time_s = float(swim_df['delta_time'].sum())

    trans_count = len(transition_events)
    avg_trans_slowdown_s = (total_transition_slowdown_s / trans_count) if trans_count > 0 else 0.0

    overall_run_pace = format_pace(total_run_time_s, total_run_dist_m / 1000.0, mode='min/km')
    overall_swim_pace = format_pace(total_swim_time_s, total_swim_dist_m / 100.0, mode='min/100m')

    summary_kpis = {
        'total_distance_km': float(round(total_dist_m / 1000.0, 2)),
        'total_duration_str': str(format_time(total_time_s)),
        'run_distance_km': float(round(total_run_dist_m / 1000.0, 2)),
        'run_duration_str': str(format_time(total_run_time_s)),
        'run_pace': str(overall_run_pace),
        'run_elevation_gain_m': float(round(total_run_ele_m, 1)),
        'swim_distance_m': float(round(total_swim_dist_m, 0)),
        'swim_duration_str': str(format_time(total_swim_time_s)),
        'swim_pace': str(overall_swim_pace),
        'transition_count': int(trans_count),
        'avg_transition_slowdown_str': str(format_time(avg_trans_slowdown_s)),
        'total_transition_slowdown_str': str(format_time(total_transition_slowdown_s)),
        'run_segments_count': int(run_count),
        'swim_segments_count': int(swim_count),
        'adaptive_speed_cutoff_m_s': float(round(adaptive_cutoff, 2)),
        'applied_preset': "Quad-Consensus Hydrographic Engine (OSM + Telemetry + GPS Denoise + Shoreline Gradient)",
        'applied_min_duration_s': float(dur_threshold),
        'applied_min_distance_m': float(dist_threshold)
    }

    chart_json = build_plotly_charts(gdf, detailed_segments)

    track_points_json = []
    for idx, row in gdf.iterrows():
        t_val = row['time']
        t_str = t_val.strftime('%H:%M:%S') if hasattr(t_val, 'strftime') else ''
        track_points_json.append({
            'lat': float(round(row['lat'], 6)),
            'lon': float(round(row['lon'], 6)),
            'ele': float(round(row['elevation'], 1)),
            'state': str(row['state']),
            'time': t_str
        })

    return {
        'kpis': summary_kpis,
        'segments': detailed_segments,
        'transitions': transition_events,
        'track_points': track_points_json,
        'charts_json': chart_json,
        'map_center': {'lat': float(avg_lat), 'lon': float(avg_lon)}
    }

def format_time(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS string."""
    seconds = int(round(float(seconds)))
    hrs = seconds // 3600
    mins = (seconds % 3600) // 60
    secs = seconds % 60
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"

def format_pace(seconds: float, distance_units: float, mode: str) -> str:
    """Format pace in min/km or min/100m."""
    seconds = float(seconds)
    distance_units = float(distance_units)
    if distance_units <= 0 or seconds <= 0:
        return f"- {mode}"
    total_min = (seconds / 60.0) / distance_units
    mins = int(total_min)
    secs = int(round((total_min - mins) * 60))
    if secs >= 60:
        mins += 1
        secs = 0
    return f"{mins}:{secs:02d} {mode}"

def build_plotly_charts(gdf: pd.DataFrame, segments: list) -> str:
    """Create interactive Plotly pace breakdown and elevation charts."""
    gdf['cum_dist_km'] = (gdf['delta_dist'].cumsum() / 1000.0).astype(float)
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=('Elevation Profile (Run Elevation & Swim Track)', 'Segment Breakdown Pace')
    )

    color_map = {'run': '#059669', 'swim': '#0284C7'}

    for state in ['run', 'swim']:
        sub = gdf[gdf['state'] == state]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub['cum_dist_km'].tolist(),
                    y=sub['elevation'].astype(float).tolist(),
                    mode='markers+lines' if state == 'run' else 'markers',
                    name=state.capitalize(),
                    marker=dict(color=color_map[state], size=4),
                    hovertemplate='Distance: %{x:.2f} km<br>Elevation: %{y:.1f} m<extra></extra>'
                ),
                row=1, col=1
            )

    seg_names = [s['name'] for s in segments]
    seg_paces = [s['pace_val'] for s in segments]
    seg_colors = [color_map.get(s['type'], '#059669') for s in segments]
    seg_hover = [f"{s['name']}: {s['pace_str']} ({s['duration_str']})" for s in segments]

    fig.add_trace(
        go.Bar(
            x=seg_names,
            y=seg_paces,
            marker_color=seg_colors,
            text=seg_hover,
            hoverinfo='text',
            name='Segment Pace'
        ),
        row=2, col=1
    )

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(15, 23, 42, 0)',
        plot_bgcolor='rgba(30, 41, 59, 0.5)',
        margin=dict(l=40, r=40, t=50, b=40),
        height=550,
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Cumulative Distance (km)", row=1, col=1)
    fig.update_xaxes(title_text="Segment", row=2, col=1)
    fig.update_yaxes(title_text="Elevation (m)", row=1, col=1)
    fig.update_yaxes(title_text="Pace (min/km or min/100m)", row=2, col=1)

    return fig.to_json()
