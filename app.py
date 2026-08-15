import os
import tempfile
import traceback
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from swimrun_analyzer import analyze_swimrun

app = FastAPI(title="Swimrun GPX Telemetry & Activity Analyzer", version="2.0.0")

# Setup Jinja2 templates directory
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Serve the main web frontend interface."""
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/upload")
async def handle_gpx_upload(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    min_duration: float = Form(0.0),
    min_distance: float = Form(0.0)
):
    """API endpoint to upload and process GPX files with adaptive tuning parameters."""
    if not file.filename.lower().endswith(".gpx"):
        raise HTTPException(status_code=400, detail="Only .gpx files are supported.")

    try:
        content = await file.read()
        
        # Analyze GPX track with adaptive mode & parameters
        result = analyze_swimrun(
            content.decode("utf-8"),
            preset_mode=mode,
            min_segment_duration_s=min_duration,
            min_segment_distance_m=min_distance
        )
        return JSONResponse(content=result)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing GPX file: {str(e)}")

if __name__ == "__main__":
    print("Starting Swimrun GPX Web Server on http://127.0.0.1:6510...")
    uvicorn.run("app:app", host="0.0.0.0", port=6510, reload=True)
