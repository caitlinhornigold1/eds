
import json
from typing import List, Optional

import ollama
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from sources import collection

router = APIRouter(prefix="/newsletter", tags=["Newsletter"])


class NewsletterRequest(BaseModel):
    prompt: str
    selected_sources: Optional[List[str]] = None
    tone: str = "professional"
    length: str = "medium"


@router.post("/generate")
def generate_newsletter(request: NewsletterRequest):

    # Validate request
    if not request.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide a newsletter prompt."
        )

    # Retrieve relevant EDS content
    query_options = {
        "query_texts": [request.prompt],
        "n_results": 10
    }

    if request.selected_sources:
        query_options["where"] = {
            "document": {"$in": request.selected_sources}
        }

    try:
        results = collection.query(**query_options)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document retrieval failed: {str(e)}"
        )

    if not documents:
        raise HTTPException(
            status_code=404,
            detail="No relevant EDS content found."
        )

    # Group retrieved chunks by document
    source_documents = {}
    source_material = []

    for doc, metadata in zip(documents, metadatas):

        title = metadata.get("document", "Unknown")

        if title not in source_documents:
            source_documents[title] = {
                "title": title,
                "organisation": metadata.get("organisation"),
                "date": metadata.get("date"),
                "url": metadata.get("url"),
                "content": []
            }

        source_documents[title]["content"].append(doc)

    # Assign source IDs to unique documents
    source_references = []
    
    for index, (title, source) in enumerate(
        source_documents.items(), start=1
    ):
        source_id = f"S{index}"

        source_references.append({
            "id": source_id,
            "title": source["title"],
            "organisation": source["organisation"],
            "date": source["date"],
            "url": source["url"]
        })

        source_material.append(f"""
SOURCE ID: {source_id}
Document: {source['title']}
Organisation: {source['organisation']}
Date: {source['date']}
URL: {source['url']}

Content:
{" ".join(source['content'])}
""")

    source_content = "\n-------------------------\n".join(
        source_material
    )

    # System instructions
    system_prompt = """
You are an assistant helping the Environmental Defence Society
(EDS) create informative newsletters.

Use ONLY the supplied EDS source material.

NEWSLETTER RULES:
- Do not invent facts, statistics, dates or information.
- Do not use outside knowledge.
- Accurately represent the original meaning of the sources.
- Use New Zealand English.
- Maintain a professional but approachable tone.
- Avoid unnecessary repetition.
- If information is insufficient, acknowledge this.
- Do NOT include citations, source IDs or URLs in the newsletter.
- The newsletter must be suitable for human editing and publication.

SOURCE EXPLANATIONS:
This is a mandatory part of the task.

For EVERY supplied source:
- Include an entry in source_explanations.
- Identify which newsletter sections use information from it.
- Describe the specific facts, findings or arguments taken from it.
- Explain how the information contributed to the newsletter.
- Do not invent contributions or claim a source supports something
  that it does not discuss.
- If a source was not useful to the newsletter, explicitly say so.

Never return an empty source_explanations array when sources
have been provided.

Return ONLY valid JSON in this structure:

{
    "title": "Newsletter title",
    "introduction": [
        "Introduction paragraph"
    ],
    "sections": [
        {
            "heading": "Section heading",
            "paragraphs": [
                "Newsletter paragraph"
            ]
        }
    ],
    "conclusion": [
        "Conclusion paragraph"
    ],
    "source_explanations": [
        {
            "source_id": "S1",
            "relevant_sections": [
                "Introduction",
                "Section heading"
            ],
            "information_used": "Specific information taken from this document.",
            "explanation": "How this source contributed to the newsletter."
        }
    ]
}

The newsletter and source explanations must remain separate.
Only use source IDs supplied in the source material.
"""

    user_prompt = f"""
Create an EDS newsletter using the following instructions.

NEWSLETTER REQUEST:
{request.prompt}

PREFERRED TONE:
{request.tone}

PREFERRED LENGTH:
{request.length}

EDS SOURCE MATERIAL:
{source_content}

Generate the newsletter and source explanations.
"""

    # Generate newsletter using Ollama
    try:
        response = ollama.chat(
            model="llama3.2:latest",
            format="json",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )

        newsletter_content = json.loads(
            response["message"]["content"]
        )

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="The AI returned an invalid JSON response."
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Newsletter generation failed: {str(e)}"
        )

    # Extract source explanations
    source_explanations = newsletter_content.pop(
        "source_explanations", []
    )

    # Match AI explanations to retrieved documents
    explanation_lookup = {
        item.get("source_id"): item
        for item in source_explanations
        if isinstance(item, dict)
    }

    validated_explanations = []

    # Include every retrieved source
    for source in source_references:

        explanation = explanation_lookup.get(
            source["id"], {}
        )

        validated_explanations.append({
            "source_id": source["id"],
            "title": source["title"],
            "organisation": source["organisation"],
            "date": source["date"],
            "url": source["url"],
            "relevant_sections": explanation.get(
                "relevant_sections", []
            ),
            "information_used": explanation.get(
                "information_used",
                "The AI did not provide an explanation. Manual review required."
            ),
            "explanation": explanation.get(
                "explanation",
                "No explanation was generated. Manual review required."
            ),
            "needs_review": not bool(explanation)
        })

    # Return newsletter and separate source explanations
    return {
        "newsletter": newsletter_content,
        "source_explanations": validated_explanations
    }
