from pydantic import BaseModel, Field, model_validator

MAX_SOURCE_LENGTH = 2000

class MinimalSource(BaseModel):

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int

    @model_validator(mode="after")
    def validate_span(self) -> "MinimalSource":

        if self.last_character_index <= self.first_character_index:
            raise ValueError(
                "last_character_index must be greater than "
                "first_character_index"
            )

        return self

class SourceDocument(BaseModel):
    file_path: str 
    text: str

class Chunk(BaseModel):
    source: MinimalSource
    text: str

class LexicalIndex(BaseModel):
    chunks: list[Chunk]
    document_lengths: list[int]
    postings: dict[str, dict[int, int]]
    average_document_length: float