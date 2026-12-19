import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/arxiv_subset.parquet")

texts = (
    df["title"].fillna("") + " [SEP] " +
    df["abstract"].fillna("")
).tolist()

model = SentenceTransformer("allenai/specter2_base")

embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Кількість оброблених текстів:", len(texts))
print("Розмірність ембеддінгів:", embeddings.shape[1])
print("Норма першого ембеддінгу:", np.linalg.norm(embeddings[0]))

os.makedirs("embeddings", exist_ok=True)

np.save("embeddings/embeddings.npy", embeddings)

print("Збережено в embeddings/embeddings.npy")