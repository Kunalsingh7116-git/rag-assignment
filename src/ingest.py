from loaders import load_pdf
from chunking import chunk_text
from utils import create_chunk_id
from embedding import embed_text
from vector_store import add_chunk

docs = load_pdf("data/book.pdf")

for doc in docs:

    chunks = chunk_text(
        doc["text"]
    )

    for i, chunk in enumerate(chunks):

        chunk_id = create_chunk_id(
            doc["source"],
            doc["page"],
            i,
            chunk
        )

        embedding = embed_text(chunk)

        add_chunk(
            chunk_id,
            embedding,
            chunk,
            doc["source"],
            doc["page"]
        )