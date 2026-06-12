import os
import pandas as pd
from groq import Groq
# Import the retrieval logic from your existing query.py file
from query import compression_retriever, client

# 1. Define a "Ground Truth" Evaluation Set (Simulating an enterprise benchmark)
EVAL_SET = [
    {
        "question": "What are the main security guidelines mentioned?",
        "expected_keywords": ["ISO 27001", "cybersecurity", "controls"]
    },
    {
        "question": "What specific financial metrics or cost savings are outlined?",
        "expected_keywords": ["AWS", "cost savings", "governance"]
    }
]

def evaluate_pipeline():
    print("🧪 Starting Automated RAG Evaluation...")
    results = []

    for item in EVAL_SET:
        q = item["question"]
        print(f"\nEvaluating Query: '{q}'")
        
        # A. Retrieve contexts using your FlashRank pipeline
        docs = compression_retriever.invoke(q)
        context_text = "\n".join([d.page_content for d in docs])
        
        # B. Get the actual answer from the LLM
        system_prompt = f"Answer the user query using ONLY this context:\n{context_text}"
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": q}],
            temperature=0.0
        )
        actual_answer = completion.choices[0].message.content

        # C. ADVANCED: LLM-as-a-Judge (Faithfulness Check)
        # We ask the LLM to score the response from 0 to 1 based strictly on context adherence
        eval_prompt = (
            "You are an AI Quality Assurance Judge.\n"
            "Analyze the given Context and the Answer. Determine if the Answer contains facts NOT found in the Context.\n"
            "Respond with exactly one number: 1 if the answer is completely faithful to the context, or 0 if it contains hallucinations.\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"ANSWER:\n{actual_answer}\n\n"
            "SCORE (0 or 1):"
        )
        
        eval_completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.0
        )
        
        try:
            faithfulness_score = int(eval_completion.choices[0].message.content.strip())
        except ValueError:
            faithfulness_score = 0 # Fallback if parsing fails

        # D. Simple Keyword Verification (Context Precision Check)
        keyword_matches = sum(1 for kw in item["expected_keywords"] if kw.lower() in context_text.lower())
        precision_ratio = keyword_matches / len(item["expected_keywords"])

        results.append({
            "Question": q,
            "Context Precision (Keyword Match)": f"{precision_ratio * 100:.1f}%",
            "Faithfulness (LLM Judge)": "100% Grounded" if faithfulness_score == 1 else "Potential Hallucination"
        })

    # 2. Display the evaluation matrix as a clean Dataframe
    df = pd.DataFrame(results)
    print("\n📊 PIPELINE PERFORMANCE MATRIX:")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60)

    # ✅ MANUALLY CLOSE CONNECTION TO PREVENT TERMINAL ERROR
    print("🧹 Cleaning up database connections...")
    compression_retriever.base_retriever.vectorstore.client.close()

if __name__ == "__main__":
    evaluate_pipeline()