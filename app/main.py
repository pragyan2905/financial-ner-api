from fastapi import FastAPI
from app.models.ner import NERRequest, NERResponse 
from app.services.ner_service import extract_entities 


app = FastAPI(title="Financial NER API", version="0.1.0")

@app.get("/")
async def read_root():
    return {"message": "Welcome to the Financial NER API!"}

@app.post("/extract-entities", response_model=NERResponse)
async def get_entities(request: NERRequest):
    """
    Accepts text input and returns identified named entities.
    """
    entities = extract_entities(request.text)
    return NERResponse(entities=entities)