import hashlib


def create_chunk_id(
    source,
    page,
    chunk_index,
    text
):
    key = (
        f"{source}_"
        f"{page}_"
        f"{chunk_index}_"
        f"{text}"
    )

    return hashlib.sha256(
        key.encode()
    ).hexdigest()