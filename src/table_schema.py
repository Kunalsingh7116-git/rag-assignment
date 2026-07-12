from pydantic import BaseModel
from typing import Optional

class ChunkMetadata(BaseModel):

    id: str

    text: str

    source: str

    document_type: str

    page: Optional[int]

    chunk_index: int

    token_count: int

    char_count: int