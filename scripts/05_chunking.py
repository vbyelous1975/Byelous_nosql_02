import os
import re
import time
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

df["length"] = df["abstract"].str.split().str.len()
df = df.nlargest(30, "length")

CHUNK_SIZE = 200
OVERLAP = 50


def fixed_chunking(text):
    words = text.split()
    chunks = []

    for start in range(0, len(words), CHUNK_SIZE - OVERLAP):
        chunks.append(" ".join(words[start:start + CHUNK_SIZE]))

        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


def semantic_chunking(text):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = []

    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > CHUNK_SIZE:
            chunks.append(" ".join(current))
            current = []

        current.append(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


strategies = {
    "arxiv-chunks-fixed": fixed_chunking,
    "arxiv-chunks-semantic": semantic_chunking
}

for index_name, chunk_function in strategies.items():

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(2)

    index = pc.Index(index_name)
    records = []

    for i, row in df.iterrows():
        chunks = chunk_function(str(row["abstract"]))

        for number, chunk in enumerate(chunks):
            records.append({
                "id": f"{i}-{number}",
                "metadata": {
                    "arxiv_id": str(row.get("arxiv_id", row.get("id", i))),
                    "title": str(row["title"]),
                    "chunk": chunk,
                    "chunk_number": number,
                    "year": str(row.get("year", "")),
                    "category": str(row.get("category", row.get("categories", "")))
                }
            })

    texts = [r["metadata"]["chunk"] for r in records]

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    for record, embedding in zip(records, embeddings):
        record["values"] = embedding.tolist()

    for start in tqdm(range(0, len(records), 100)):
        index.upsert(vectors=records[start:start + 100])

    print("\nІндекс:", index_name)
    print("Кількість фрагментів:", len(records))


time.sleep(10)

queries = [
    "Machine learning for medical image analysis",
    "Quantum computing and quantum information",
    "Neural networks for natural language processing"
]

for query in queries:
    print("\nПошуковий запит:", query)

    vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    for index_name in strategies:
        index = pc.Index(index_name)

        results = index.query(
            vector=vector,
            top_k=5,
            include_metadata=True
        )

        print("\nСтратегія:", index_name)

        for i, match in enumerate(results.matches, 1):
            print(f"\nРезультат {i}, Score: {match.score:.4f}")
            print("Назва:", match.metadata["title"])
            print("Фрагмент:", match.metadata["chunk"][:250])