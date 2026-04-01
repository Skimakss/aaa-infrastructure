import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sergeyzh/rubert-mini-frida"

class ModelService:
    def __init__(self):
        self.tokenizer = None
        self.model = None

    def load_model(self):
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME)
        self.model.eval()

    def get_embedding(self, text: str):
        if self.tokenizer is None or self.model is None:
            raise RuntimeError("Model is not loaded")
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
        )
        with torch.no_grad():
            outputs = self.model(**encoded)
        token_embeddings = outputs.last_hidden_state
        mask = encoded["attention_mask"]
        mask = mask.unsqueeze(-1).type_as(token_embeddings)
        summed = (token_embeddings * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1e-9)
        embedding = summed / lengths
        return embedding[0].tolist()
    
model_service = ModelService()