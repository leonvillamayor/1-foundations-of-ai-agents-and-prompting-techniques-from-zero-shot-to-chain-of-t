from rank_bm25 import BM25Okapi

# Una vez: indexar tu corpus
tokenized = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized)

# En cada consulta: puntuar
scores = bm25.get_scores(query.lower().split())
top_docs = [documents[i] for i in scores.argsort()[-5:][::-1]]