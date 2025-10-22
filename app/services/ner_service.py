from transformers import pipeline
from app.models.ner import Entity
import torch 

model_name = "Jean-Baptiste/roberta-large-ner-english" 
print(f"Loading Hugging Face NER model: {model_name}...")
try:
    ner_pipeline = pipeline("ner", model=model_name, tokenizer=model_name, aggregation_strategy="simple")
    print("Hugging Face NER model loaded successfully.")
except Exception as e:
    print(f"Error loading model {model_name}: {e}")
    ner_pipeline = None



def extract_entities(text: str) -> list[Entity]:
    
    if not text or not ner_pipeline: 
        return []

    try:
        results = ner_pipeline(text)
    except Exception as e:
        print(f"Error during NER pipeline processing: {e}")
        return []

    entities = []
    for entity_group in results:
       
        entities.append(
            Entity(
                text=entity_group['word'],
                label=entity_group['entity_group'], 
                start_char=entity_group['start'],
                end_char=entity_group['end']
            )
        )
    return entities