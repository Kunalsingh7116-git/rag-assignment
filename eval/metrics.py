import math


def recall_at_k(retrieved, relevant, k=5):

    retrieved_k = retrieved[:k]

    hits = len(
        set(retrieved_k) &
        set(relevant)
    )

    if len(relevant) == 0:
        return 0.0

    return hits / len(relevant)


def mrr(retrieved, relevant):

    for rank, doc in enumerate(retrieved, start=1):

        if doc in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k=5):

    dcg = 0

    for i, doc in enumerate(retrieved[:k]):

        if doc in relevant:
            dcg += 1 / math.log2(i + 2)

    ideal_hits = min(
        len(relevant),
        k
    )

    idcg = sum(
        1 / math.log2(i + 2)
        for i in range(ideal_hits)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def context_precision(
        retrieved,
        relevant,
        k=5
):

    retrieved_k = retrieved[:k]

    hits = len(
        set(retrieved_k) &
        set(relevant)
    )

    if len(retrieved_k) == 0:
        return 0.0

    return hits / len(retrieved_k)


def hit_rate(
        retrieved,
        relevant,
        k=5
):

    return float(
        len(
            set(retrieved[:k])
            &
            set(relevant)
        ) > 0
    )