from pathlib import Path

from src.chunker import chunk_text
from src.embedder import Embedder
from src.retriever import Retriever

def main():
    # 1. Load documents
    file_path = Path(__file__).parent.parent / "data" / "documents.txt"

    text = file_path.read_text(encoding="utf-8")

    # 2. Chunking
    documents = chunk_text(text)

    # 3. Embedding
    embedder = Embedder()

    # 4. Build retriever
    retriever = Retriever(embedder, documents)

    # 5. User query
    query = "Python là gì?"

    # 6. Search Top-K
    results = retriever.search(query, top_k=3)

    # 7. Print ranking
    print(f"\nQuery: {query}\n")
    print("Top-K Results:")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Content: {result['content']}")

if __name__ == "__main__":
    main()