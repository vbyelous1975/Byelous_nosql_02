import os
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-specter2"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)

df = pd.read_parquet("data/arxiv_subset.parquet")
embeddings = np.load("embeddings/embeddings.npy")


def encode_query(query):
    return model.encode(
        query,
        normalize_embeddings=True
    )


def search(query, filters=None):
    vector = encode_query(query)

    results = index.query(
        vector=vector.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter=filters
    )

    print("\nЗапит:", query)
    print("Фільтр:", filters)

    if not results.matches:
        print("Статей не знайдено")

    for i, match in enumerate(results.matches, 1):
        metadata = match.metadata

        print(f"\nРезультат {i}")
        print("Score:", round(match.score, 4))
        print("Назва:", metadata.get("title"))
        print("Категорія:", metadata.get("category"))
        print("Рік:", metadata.get("year"))
        print("Abstract:", metadata.get("abstract"))

    return results


query = "teaching machines to recognize objects in pictures"

print("\nЧистий семантичний пошук")
search(query)

print("\nПошук з фільтрацією")

current_year = datetime.now().year

search(
    "reinforcement learning",
    {
        "year": {"$gte": current_year - 4},
        "category": {"$in": ["cs.LG"]}
    }
)

search(
    "reinforcement learning",
    {
        "year": {"$lt": 2015}
    }
)

print("\nПорівняння метрик схожості")

q = encode_query(query)

dot = embeddings @ q

cosine = dot / (
    np.linalg.norm(embeddings, axis=1)
    * np.linalg.norm(q)
)

l2 = np.linalg.norm(embeddings - q, axis=1)

cosine_top = np.argsort(-cosine)[:TOP_K]
dot_top = np.argsort(-dot)[:TOP_K]
l2_top = np.argsort(l2)[:TOP_K]


def show_results(name, indices, scores):
    print("\nМетрика:", name)

    for rank, i in enumerate(indices, 1):
        print(
            rank,
            df.iloc[i]["title"],
            round(float(scores[i]), 4)
        )


show_results("Cosine similarity", cosine_top, cosine)
show_results("Dot product", dot_top, dot)
show_results("L2-distance", l2_top, l2)

print("\nПорівняння результатів:")

print(
    "Cosine та Dot product збігаються:",
    np.array_equal(cosine_top, dot_top)
)

print(
    "Cosine та L2 збігаються:",
    np.array_equal(cosine_top, l2_top)
)