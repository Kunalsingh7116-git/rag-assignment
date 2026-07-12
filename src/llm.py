import os
import google.generativeai as genai
import anthropic

from src.config import (
    get_config,
    get_llm_provider
)

config = get_config()
llm = get_llm_provider(config)


def answer(question, chunks):

    context = "\n\n".join(
        [
            f"[{c['id']}]\n{c['text']}"
            for c in chunks
        ]
    )

    prompt = f"""
You are a question answering assistant.

Answer ONLY using the information present in the context.

If the answer is not present in the context, reply exactly:

I could not find relevant information.

Keep the answer short (2-3 sentences).

Context:
{context}

Question:
{question}

Answer:
"""

    response = str(llm.generate(prompt))

    print("\nLLM RESPONSE:")
    print(response)

    return response

if __name__ == "__main__":

    from src.retrieval import retrieve

    question = "What is REST?"

    chunks = retrieve(question)

    response = answer(
        question,
        chunks
    )

    print(response)


from src.retrieval import retrieve

def ask_question(question, chunks=None):

    if chunks is None:
        chunks = retrieve(question)

    if not chunks:
        return "I could not find relevant information."

    return answer(question, chunks)