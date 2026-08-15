# Swimrun GPX Telemetry & Activity Analyzer 🏊‍♂️🏃‍♀️

A specialized Swimrun activity analyzer that parses `.gpx` tracks, automatically fetches water body polygons from OpenStreetMap (`osmnx`), reprojects geometries to metric coordinates (SWEREF99 TM / UTM), and applies shoreline buffer logic (+3m land / -2m water) to compute detailed telemetry for:

1. **Moving on Land (Run)**: Measured in `min/km`, total distance (km), total time.
2. **Moving in Water (Swim)**: Measured in `min/100m`, total distance (m), total time.
3. **Shoreline Transitions (Land <-> Water)**: Measured in seconds/minutes spent in transition zones, transition counts, entry/exit times.
4. **Running Elevation**: Elevation profile graph and total elevation gain (ascent).

---

## 🚀 Web Application Server (Port 6510)

The web frontend runs on **port 6510** (`http://127.0.0.1:6510`).

### Installation & Dependencies

```bash
cd /home/johansiedberg/Projects/Swimrun_GPX
pip install -r requirements.txt
```

### Run Server

```bash
python app.py
# Or directly via uvicorn:
uvicorn app:app --host 0.0.0.0 --port 6510 --reload
```

Then navigate to: **[http://127.0.0.1:6510](http://127.0.0.1:6510)** in your browser!

---

## 🛠️ Tech Stack & Spatial Logic

- **Backend**: FastAPI, Uvicorn, Python 3
- **Spatial Processing**: GeoPandas, OSMnx, Shapely, PyProj
- **GPX Parsing**: gpxpy
- **Frontend & Visualization**: Leaflet.js, Plotly.js, Vanilla HTML5/CSS3 (Dark Mode Theme)
