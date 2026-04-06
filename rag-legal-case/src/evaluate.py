import json
from sentence_transformers import SentenceTransformer, util
from rag_pipeline import ask_question

model = SentenceTransformer('all-MiniLM-L6-v2')

with open("evaluation/questions.json") as f:
    questions = json.load(f)

results = []
correct = 0

for q in questions:
    generated = ask_question(q["question"])

    emb1 = model.encode(q["expected_answer"], convert_to_tensor=True)
    emb2 = model.encode(generated, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2).item()

    if score > 0.7:
        correct += 1

    results.append({
        "question": q["question"],
        "expected": q["expected_answer"],
        "generated": generated,
        "score": score
    })

accuracy = correct / len(questions)

print("\nFinal Accuracy:", accuracy)

# Save results
with open("outputs/evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)