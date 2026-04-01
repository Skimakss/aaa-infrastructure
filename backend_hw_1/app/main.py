from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse
from app.model_service import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load_model()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest):
    try:
        embedding = model_service.get_embedding(request.text)
        return {"embedding": embedding}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))