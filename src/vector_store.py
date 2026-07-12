import lancedb

db = lancedb.connect("./vectors")

try:
    table = db.open_table("chunks")

except:

    table = db.create_table(
        "chunks",
        data=[
            {
                "id": "dummy",
                "vector": [0.0] * 384,
                "text": "",
                "source": "",
                "page": 0
            }
        ]
    )

    table.delete("id='dummy'")


def add_chunk(
    chunk_id,
    embedding,
    chunk,
    source,
    page
):

    table.add([
        {
            "id": chunk_id,
            "vector": embedding,
            "text": chunk,
            "source": source,
            "page": page
        }
    ])

    