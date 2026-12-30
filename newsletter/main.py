
from fastapi import FastAPI

from sources import router as sources_router
from newsletter import router as newsletter_router

app = FastAPI(title="EDS Newsletter API")

app.include_router(sources_router)
app.include_router(newsletter_router)


@app.get("/")
def home():
    return {"message": "EDS Newsletter API is running"}
