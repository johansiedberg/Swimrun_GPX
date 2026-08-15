import os
import json
from swimrun_analyzer import analyze_swimrun

gpx_path = os.path.join("Sample", "Borås_Swimrun_2022.gpx")

if not os.path.exists(gpx_path):
    print(f"Error: {gpx_path} not found.")
else:
    print(f"Analyzing {gpx_path} with Dual-Engine Consensus...")
    with open(gpx_path, "r", encoding="utf-8") as f:
        gpx_data = f.read()

    result = analyze_swimrun(gpx_data)

    print("\n==========================================")
    print("  SWIMRUN DUAL-ENGINE CONSENSUS REPORT    ")
    print("==========================================")
    print(f"Total Distance:       {result['kpis']['total_distance_km']} km")
    print(f"Total Duration:       {result['kpis']['total_duration_str']}")
    print(f"Run Distance:         {result['kpis']['run_distance_km']} km ({result['kpis']['run_segments_count']} segments)")
    print(f"Run Pace:             {result['kpis']['run_pace']}")
    print(f"Swim Distance:        {result['kpis']['swim_distance_m']} m ({result['kpis']['swim_segments_count']} segments)")
    print(f"Swim Pace:            {result['kpis']['swim_pace']}")
    print(f"Total Transitions:    {result['kpis']['transition_count']}")
    print("==========================================\n")
    print(f"First 5 Segments:")
    for seg in result['segments'][:5]:
        print(f"  [{seg['name']}] ({seg['type'].upper()}): {seg['dist_m']}m, {seg['duration_str']}, Pace: {seg['pace_str']}")
