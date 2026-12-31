
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from sources import router as sources_router
from newsletter import router as newsletter_router

app = FastAPI(title="EDS Newsletter API")

app.include_router(sources_router)
app.include_router(newsletter_router)

BASE_DIR = Path(__file__).resolve().parent


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def stylesheet():
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.get("/script.js")
def javascript():
    return FileResponse(
        BASE_DIR / "script.js",
        media_type="application/javascript"
    )
