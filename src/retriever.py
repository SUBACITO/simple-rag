import numpy as np

class Retriever:
    def __init__(self, embedder, documents):
        self.embedder = embedder
        self.documents = documents

        # Convert all documents into vectors
        self.vectors = embedder.encode(documents)

    def search(self, query: str, top_k: int = 3):
        # Convert query into vector
        query_vector = self.embedder.encode([query])[0]

        print(f"Query vector: {query_vector}")

        # Cosine similarity
        # Vectors are normalized, so dot product = cosine similarity
        scores = np.dot(self.vectors, query_vector)

        # Get indices sorted by descending similarity
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append({
                "content": self.documents[index],
                "score": float(scores[index])
            })

        return results