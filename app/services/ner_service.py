from transformers import pipeline
from app.models.ner import Entity
import torch # Ensure torch is imported

# --- Use the UNBIAS NER model ---
model_name = "newsmediabias/UNBIAS-Named-Entity-Recognition" # <-- CHANGE THIS LINE
print(f"Loading Hugging Face NER model: {model_name}...")
try:
    # Note: Check if this model requires a specific task or aggregation strategy
    # Defaulting to "ner" and "simple" for now.
    ner_pipeline = pipeline("ner", model=model_name, tokenizer=model_name, aggregation_strategy="simple")
    print("Hugging Face NER model loaded successfully.")
except Exception as e:
    print(f"Error loading model {model_name}: {e}")
    ner_pipeline = None
# --- End of Model Loading ---


def extract_entities(text: str) -> list[Entity]:
    """
    Uses a Hugging Face transformer model for Named Entity Recognition.
    Returns a list of identified entities.
    """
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