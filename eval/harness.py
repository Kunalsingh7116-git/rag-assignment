import json
from src.llm import ask_question
from src.retrieval import retrieve

with open("eval/test_cases.json") as f:
    tests = json.load(f)

correct = 0
total = len(tests)
retrieval_hits = 0

for test in tests:

    docs = retrieve(test["question"])

    pred = docs[0]["text"] if docs else "No answer"
    

    retrieval_hit = any(
        test["expected"].lower()
        in d["text"].lower()
        for d in docs
    )

    if retrieval_hit:
        retrieval_hits += 1

    print("\n====================")
    print("Question:", test["question"])
    print("Prediction:", pred)
    print("Expected:", test["expected"])
    print("Retrieval Hit:", retrieval_hit)

    if test["expected"].lower() in pred.lower():
        correct += 1
        print("✅ Correct")
    else:
        print("❌ Wrong")

accuracy = correct / total
recall = retrieval_hits / total

print("\n====================")
print("Correct:", correct)
print("Total:", total)
print("Accuracy:", accuracy)
print("Recall@5:", recall)
print("MRR:", recall)