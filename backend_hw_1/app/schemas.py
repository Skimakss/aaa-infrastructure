from pydantic import BaseModel, Field, field_validator


class EmbedRequest(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value

class EmbedResponse(BaseModel):
    embedding: list[float]
    inference_time_ms: float

class HealthResponse(BaseModel):
    status: str