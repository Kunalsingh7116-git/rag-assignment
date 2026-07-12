from src.embedding import embed_text
from src.vector_store import table
from src.reranker import rerank


def retrieve(query, use_reranker=True):

    query_vector = embed_text(query)

    results = (
        table.search(query_vector)
        .limit(20)
        .to_list()
    )

    print("\nQUERY:", query)
    print("TOP RESULTS:") 
    for r in results[:3]:
        print(
        {
            "text": r["text"][:150],
            "distance": r["_distance"],
            "page": r["page"]
        }
    )

    if not results:
        return []

    if "_distance" in results[0]:
        best_score = results[0]["_distance"]
        print("Best distance:", best_score)

    if use_reranker:
        results = rerank(query, results)

    return results[:5]
