
import chromadb
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional, List

router = APIRouter(prefix="/sources", tags=["Sources"])

# Connect to existing ChromaDB database
chroma_client = chromadb.PersistentClient(
    path="../edstest/my_vector_db"
)

collection = chroma_client.get_collection(
    name="eds_documents"
)


# Request model for searching
class SourceSearchRequest(BaseModel):
    query: str
    selected_sources: Optional[List[str]] = None
    limit: int = 5


# Retrieve available documents
@router.get("/")
def get_sources():

    results = collection.get(
        include=["metadatas"]
    )

    sources = {}

    for metadata in results["metadatas"]:
        document = metadata.get("document", "Unknown")

        if document not in sources:
            sources[document] = {
                "title": document,
                "organisation": metadata.get("organisation"),
                "date": metadata.get("date"),
                "url": metadata.get("url")
            }

    return list(sources.values())


# Search document content
@router.post("/search")
def search_sources(request: SourceSearchRequest):

    query_options = {
        "query_texts": [request.query],
        "n_results": request.limit
    }

    # Restrict search to selected documents
    if request.selected_sources:
        query_options["where"] = {
            "document": {
                "$in": request.selected_sources
            }
        }

    results = collection.query(**query_options)

    matches = []

    for doc, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        matches.append({
            "content": doc,
            "title": metadata.get("document"),
            "organisation": metadata.get("organisation"),
            "date": metadata.get("date"),
            "url": metadata.get("url"),
            "distance": distance
        })

    return {"matches": matches}
