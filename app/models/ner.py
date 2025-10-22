from pydantic import BaseModel
from typing import List

class NERRequest(BaseModel):
    """Defines the structure for the input text."""
    text: str

class Entity(BaseModel):
    """Defines the structure for a single recognized entity."""
    text: str
    label: str 
    start_char: int
    end_char: int

class NERResponse(BaseModel):
    """Defines the structure for the list of entities returned."""
    entities: List[Entity]

