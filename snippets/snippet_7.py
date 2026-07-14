import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
doc_vecs = model.encode(documents)
query_vec = model.encode(query)

scores = doc_vecs @ query_vec.T  # cosine si están normalizados
top_k = np.argsort(scores.flatten())[-5:]