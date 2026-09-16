from pydantic import BaseModel, Field, model_validator


MAX_SOURCE_LENGTH = 2000


class MinimalSource(BaseModel):

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int

    @model_validator(mode="after")
    def validate_span(self) -> "MinimalSource":
        start = self.first_character_index
        end = self.last_character_index

        if end <= start:
            raise ValueError(
                "last_character_index must be greater than "
                "first_character_index"
            )

        if end - start > MAX_SOURCE_LENGTH:
            raise ValueError(
                f"Source span must not exceed {MAX_SOURCE_LENGTH} characters"
            )

        return self