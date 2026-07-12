from fastapi import FastAPI
from src.schema import QueryRequest
from src.llm import ask_question

app = FastAPI()


@app.get("/")
def home():

    return {
        "message": "RAG API Running"
    }


@app.post("/query")
def query(req: QueryRequest):

    try:

        answer = ask_question(
            req.question
        )

        return {
            "question": req.question,
            "answer": answer
        }

    except Exception as e:

        return {
            "error": str(e)
        }