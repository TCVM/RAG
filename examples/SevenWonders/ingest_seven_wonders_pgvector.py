import json
import os
import time
import uuid

import requests
from datasets import load_dataset
import psycopg
from pgvector.psycopg import register_vector

# Ajusta estas variables según tu docker-compose y entorno local.
PGVECTOR_HOST = os.environ.get("PGVECTOR_HOST", "localhost")
PGVECTOR_PORT = int(os.environ.get("PGVECTOR_PORT", "5433"))
PGVECTOR_DB = os.environ.get("PGVECTOR_DB", "pgvdb")
PGVECTOR_USER = os.environ.get("PGVECTOR_USER", "postgres")
PGVECTOR_PASS = os.environ.get("PGVECTOR_PASS", "511551")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "16"))
EMBED_TIMEOUT = int(os.environ.get("EMBED_TIMEOUT", "180"))
EMBED_RETRIES = int(os.environ.get("EMBED_RETRIES", "3"))

DATASET_NAME = "bilgeyucel/seven-wonders"
COLLECTION_NAME = "seven-wonders"
OUTPUT_TABLE = "document_chunk"  # Tabla que usa OpenWebUI


def create_pgvector_connection():
    conn_str = (
        f"host={PGVECTOR_HOST} port={PGVECTOR_PORT} dbname={PGVECTOR_DB} "
        f"user={PGVECTOR_USER} password={PGVECTOR_PASS}"
    )
    conn = psycopg.connect(conn_str)
    register_vector(conn)
    return conn


def get_embeddings(texts):
    embeddings = []
    for text in texts:
        payload = {
            "model": EMBEDDING_MODEL,
            "prompt": text,  # Ollama usa 'prompt', no 'input'
        }
        last_error = None
        data = None

        for attempt in range(1, EMBED_RETRIES + 1):
            try:
                resp = requests.post(
                    f"{OLLAMA_BASE_URL}/api/embeddings",
                    json=payload,
                    timeout=EMBED_TIMEOUT,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt == EMBED_RETRIES:
                    raise
                time.sleep(min(attempt, 5))

        if data is None:
            raise RuntimeError(f"No se pudo obtener embedding: {last_error}")

        if isinstance(data, dict) and "embedding" in data:
            embedding = data["embedding"]
            if embedding:  # Verificar que no esté vacío
                embeddings.append(embedding)
            else:
                raise ValueError(
                    f"Ollama devolvió embedding vacío para: {text[:50]}..."
                )
        else:
            raise ValueError(f"Formato inesperado de Ollama: {data}")

    return embeddings


def ensure_table(conn, dim):
    with conn.cursor() as cur:
        # Crear tabla con esquema de OpenWebUI
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS {OUTPUT_TABLE} ("
            "id TEXT PRIMARY KEY,"
            "vector VECTOR(NULL),"  # Será actualizado con la dimensión correcta
            "collection_name TEXT NOT NULL,"
            "text TEXT,"
            "vmetadata JSONB"
            ");"
        )

        # Actualizar la columna vector con la dimensión correcta
        cur.execute(
            f"ALTER TABLE {OUTPUT_TABLE} "
            f"ALTER COLUMN vector SET DATA TYPE VECTOR({dim}) USING vector::VECTOR({dim});"
        )

        # Crear índices como lo hace OpenWebUI
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{OUTPUT_TABLE}_collection_name "
            f"ON {OUTPUT_TABLE} (collection_name);"
        )

        # Crear índice vectorial (cosine similarity)
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{OUTPUT_TABLE}_vector "
            f"ON {OUTPUT_TABLE} USING ivfflat (vector vector_cosine_ops) "
            f"WITH (lists = 100);"
        )

        conn.commit()


def insert_batch(conn, rows):
    with conn.cursor() as cur:
        # Insertar directamente en el esquema de OpenWebUI
        cur.executemany(
            f"INSERT INTO {OUTPUT_TABLE} (id, collection_name, text, vector, vmetadata) "
            "VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET vector = EXCLUDED.vector, text = EXCLUDED.text, vmetadata = EXCLUDED.vmetadata;",
            rows,
        )
        conn.commit()


def main():
    print("Cargando dataset...")
    dataset = load_dataset(DATASET_NAME, split="train")
    print(f"Dataset cargado: {len(dataset)} registros")

    docs = []
    for i, item in enumerate(dataset):
        content = item.get("content") or item.get("text") or ""
        metadata = item.get("meta") or {}
        docs.append(
            {
                "id": str(uuid.uuid4()),
                "content": content,
                "metadata": metadata,
                "index": i,
            }
        )

    if not docs:
        raise RuntimeError("No se encontraron documentos en el dataset")

    conn = create_pgvector_connection()

    print("Generando embeddings de las primeras filas para detectar dimensión...")
    sample_texts = [docs[0]["content"]]
    sample_embeddings = get_embeddings(sample_texts)
    dim = len(sample_embeddings[0])
    print(f"Dimensión de embedding detectada: {dim}")
    ensure_table(conn, dim)

    print("Insertando documentos en pgvector (esquema OpenWebUI)...")
    batch = []
    for i in range(0, len(docs), BATCH_SIZE):
        batch_docs = docs[i : i + BATCH_SIZE]
        texts = [doc["content"] for doc in batch_docs]
        embeddings = get_embeddings(texts)
        for doc, embedding in zip(batch_docs, embeddings):
            # Formato: (id, collection_name, text, vector, vmetadata)
            batch.append(
                (
                    doc["id"],
                    COLLECTION_NAME,
                    doc["content"],
                    embedding,
                    json.dumps({"index": doc["index"], **doc["metadata"]}),
                )
            )
        insert_batch(conn, batch)
        print(f"Insertados {min(i + BATCH_SIZE, len(docs))}/{len(docs)} documentos")
        batch.clear()

    conn.close()
    print("\n✓ Ingesta completada.")
    print(f"✓ Tabla: {OUTPUT_TABLE}")
    print(f"✓ Colección: {COLLECTION_NAME}")
    print(f"✓ {len(docs)} documentos con embeddings en pgvector")
    print("\nAhora puedes:")
    print("1. Abre http://localhost:8180")
    print("2. Ve a Knowledge / Document Library")
    print(f"3. Busca la colección '{COLLECTION_NAME}'")
    print("4. Usa preguntas del tipo: 'Describe el Faro de Alejandría'")


if __name__ == "__main__":
    main()
