import os
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index("arxiv-specter2")

df = pd.read_parquet("data/arxiv_subset.parquet")
embeddings = np.load("embeddings/embeddings.npy")

print("Стовпці:", df.columns.tolist())

if "year" not in df.columns:
    df["year"] = pd.to_datetime(
        df["update_date"], errors="coerce"
    ).dt.year

category_col = "category" if "category" in df.columns else "categories"

batch_size = 100

for start in range(0, len(df), batch_size):
    end = min(start + batch_size, len(df))
    vectors = []

    for i in range(start, end):
        row = df.iloc[i]

        vectors.append({
            "id": str(i),
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": str(row.get("arxiv_id", row.get("id", i))),
                "title": str(row["title"]),
                "abstract": str(row["abstract"])[:500],
                "year": int(row["year"]),
                "category": str(row[category_col]).split()
            }
        })

    index.upsert(vectors=vectors)
    print(f"Оновлено: {end}/{len(df)}")

time.sleep(10)

print("Оновлення завершено!")
print(index.describe_index_stats())