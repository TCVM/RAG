import os
from threading import Lock
from typing import Any

from datasets import load_dataset
from fastapi import FastAPI, HTTPException
from haystack import Document, Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.embedders.ollama import (
    OllamaDocumentEmbedder,
    OllamaTextEmbedder,
)
from haystack_integrations.components.generators.ollama import OllamaGenerator
from pydantic import BaseModel


app = FastAPI()

EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "bge-m3")
MODEL_NAME = os.environ.get("MODEL_NAME", "llama3.2")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DATASET_NAME = os.environ.get("DATASET_NAME", "bilgeyucel/seven-wonders")
DATASET_SPLIT = os.environ.get("DATASET_SPLIT", "train")
DOC_EMBED_BATCH_SIZE = int(os.environ.get("DOC_EMBED_BATCH_SIZE", "8"))
EMBED_TIMEOUT = int(os.environ.get("EMBED_TIMEOUT", "180"))
GENERATION_TIMEOUT = int(os.environ.get("GENERATION_TIMEOUT", "450"))

PROMPT_TEMPLATE = """
Given the following information, answer the question.

Context:
{% for document in documents %}
{{ document.content }}
{% endfor %}

Question: {{ question }}
Answer:
"""

_pipeline_lock = Lock()
_pipeline: Pipeline | None = None
_pipeline_init_error: str | None = None


def build_pipeline() -> Pipeline:
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    docs = [Document(content=doc["content"], meta=doc["meta"]) for doc in dataset]

    document_store = InMemoryDocumentStore()

    doc_embedder = OllamaDocumentEmbedder(
        model=EMBEDDING_MODEL_NAME,
        url=OLLAMA_BASE_URL,
        batch_size=DOC_EMBED_BATCH_SIZE,
        timeout=EMBED_TIMEOUT,
    )
    docs_with_embeddings = doc_embedder.run(docs)
    document_store.write_documents(docs_with_embeddings["documents"])

    text_embedder = OllamaTextEmbedder(
        model=EMBEDDING_MODEL_NAME,
        url=OLLAMA_BASE_URL,
        timeout=EMBED_TIMEOUT,
    )
    retriever = InMemoryEmbeddingRetriever(document_store)
    prompt_builder = PromptBuilder(template=PROMPT_TEMPLATE)
    generator = OllamaGenerator(
        model=MODEL_NAME,
        url=OLLAMA_BASE_URL,
        generation_kwargs={
            "num_predict": 1000,
            "temperature": 0.5,
        },
        timeout=GENERATION_TIMEOUT,
    )

    pipeline = Pipeline()
    pipeline.add_component("text_embedder", text_embedder)
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("prompt_builder", prompt_builder)
    pipeline.add_component("llm", generator)
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "llm")
    return pipeline


def get_pipeline() -> Pipeline:
    global _pipeline
    global _pipeline_init_error

    if _pipeline is not None:
        return _pipeline

    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline

        try:
            _pipeline = build_pipeline()
            _pipeline_init_error = None
            return _pipeline
        except Exception as exc:
            _pipeline_init_error = str(exc)
            raise


class ChatRequest(BaseModel):
    messages: list[dict[str, Any]]
    model: str = "haystack-rag"


@app.get("/health")
async def health() -> dict[str, str]:
    if _pipeline is not None:
        return {"status": "ready"}
    if _pipeline_init_error:
        return {"status": "error", "detail": _pipeline_init_error}
    return {"status": "starting"}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    try:
        user_message = request.messages[-1]["content"] if request.messages else ""
        pipeline = get_pipeline()
        result = pipeline.run(
            {
                "text_embedder": {"text": user_message},
                "prompt_builder": {"question": user_message},
            }
        )
        response_text = result["llm"]["replies"][0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "id": "chatcmpl-haystack",
        "object": "chat.completion",
        "created": 1234567890,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "haystack-rag",
                "object": "model",
                "created": 1234567890,
                "owned_by": "haystack",
            }
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
