from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse
from app.model_service import model_service
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
        return {
            "embedding": embedding,
            "inference_time_ms": model_service.last_inference_time_ms,
        }
    except Exception:
        logger.exception("Failed to generate embedding")
        raise HTTPException(status_code=500, detail="Internal server error")