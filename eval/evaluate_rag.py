import os
import sys
import pandas as pd
import nltk
from dotenv import load_dotenv

# Download nltk stop words if not already present
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

# Dynamic stop words: French + English merged — loaded once at module level
STOP_WORDS = set(stopwords.words("french")) | set(stopwords.words("english"))

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pipeline import create_rag_chain

load_dotenv()



EVALUATION_DATA = [
    # --- politique_retour.txt ---
    {
        "question": "Quelle est la politique de retour ?",
        "ground_truth": "Vous disposez de 30 jours pour retourner un produit dans son état d'origine.",
        "expected_sources": ["politique_retour.txt"],
        "in_scope": True,
    },
    {
        "question": "Puis-je retourner un produit défectueux ?",
        "ground_truth": "Oui, contactez le support sous 48h avec une photo. Les frais de retour sont pris en charge et un remplacement est envoyé.",
        "expected_sources": ["politique_retour.txt"],
        "in_scope": True,
    },
    {
        "question": "Combien de temps pour être remboursé après un retour ?",
        "ground_truth": "Le remboursement est effectué sous 5 à 10 jours ouvrés après réception du colis.",
        "expected_sources": ["politique_retour.txt"],
        "in_scope": True,
    },
    # --- livraison_garantie.txt ---
    {
        "question": "Quels sont les délais de livraison ?",
        "ground_truth": "La livraison standard prend 3 à 5 jours ouvrés, l'express 1 à 2 jours.",
        "expected_sources": ["livraison_garantie.txt"],
        "in_scope": True,
    },
    {
        "question": "La livraison est-elle gratuite ?",
        "ground_truth": "Oui, la livraison est gratuite pour toute commande supérieure à 50 euros.",
        "expected_sources": ["livraison_garantie.txt"],
        "in_scope": True,
    },
    {
        "question": "Quelle est la garantie sur les produits électroniques ?",
        "ground_truth": "Tous les produits électroniques bénéficient d'une garantie constructeur de 2 ans minimum.",
        "expected_sources": ["livraison_garantie.txt"],
        "in_scope": True,
    },
    # --- faq_produits.txt ---
    {
        "question": "Les smartphones sont-ils déverrouillés tous opérateurs ?",
        "ground_truth": "Oui, tous les smartphones vendus sur ShopVite sont déverrouillés et compatibles avec tous les opérateurs.",
        "expected_sources": ["faq_produits.txt"],
        "in_scope": True,
    },
    {
        "question": "Quelle configuration choisir pour le télétravail ?",
        "ground_truth": "Un processeur i5 ou Ryzen 5, 8 Go de RAM et un SSD de 256 Go sont recommandés pour le télétravail bureautique.",
        "expected_sources": ["faq_produits.txt"],
        "in_scope": True,
    },
    # --- Ecommerce_FAQ_Chatbot_dataset.json ---
    {
        "question": "What payment methods do you accept?",
        "ground_truth": "We accept major credit cards, debit cards, and PayPal.",
        "expected_sources": ["Ecommerce_FAQ_Chatbot_dataset.json"],
        "in_scope": True,
    },
    {
        "question": "How can I track my order?",
        "ground_truth": "Log into your account and go to the Order History section to find tracking information.",
        "expected_sources": ["Ecommerce_FAQ_Chatbot_dataset.json"],
        "in_scope": True,
    },
    {
        "question": "Can I cancel my order?",
        "ground_truth": "You can cancel your order if it has not been shipped yet by contacting customer support.",
        "expected_sources": ["Ecommerce_FAQ_Chatbot_dataset.json"],
        "in_scope": True,
    },
    # --- Out-of-scope (must politely refuse) ---
    {
        "question": "Qui a gagné la Coupe du Monde 2022 ?",
        "ground_truth": "Je suis désolé, je n'ai pas d'information à ce sujet.",
        "expected_sources": [],
        "in_scope": False,
    },
    {
        "question": "Quelle est la météo à Paris aujourd'hui ?",
        "ground_truth": "Je suis désolé, je n'ai pas d'information à ce sujet.",
        "expected_sources": [],
        "in_scope": False,
    },
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list:
    """
    Tokenize text into meaningful words using nltk stop words (FR + EN).
    Filters out:
    - stop words from nltk (French + English, ~350 tokens total)
    - tokens shorter than 3 characters
    - non-alphabetic tokens (numbers, punctuation)
    """
    return [
        w for w in text.lower().split()
        if w not in STOP_WORDS and len(w) > 2 and w.isalpha()
    ]


def evaluate_faithfulness(answer: str, ground_truth: str) -> float:
    """
    Faithfulness: measures whether the answer contains the key information
    from the ground truth. Stop words are filtered via nltk so only
    meaningful terms are weighted.
    Scale: 0.0 → 1.0
    """
    key_tokens = tokenize(ground_truth)
    if not key_tokens:
        return 0.0

    answer_lower = answer.lower()
    matches = sum(1 for token in key_tokens if token in answer_lower)
    return round(min(matches / len(key_tokens), 1.0), 3)


def evaluate_relevancy(answer: str, question: str) -> float:
    """
    Answer Relevancy: measures how well the answer addresses the question.
    Computed as the word overlap between significant terms in the question
    and the answer, using nltk stop words for filtering.
    Scale: 0.0 → 1.0
    """
    question_tokens = set(tokenize(question))
    answer_tokens = set(tokenize(answer))

    if not question_tokens:
        return 0.0

    overlap = len(question_tokens & answer_tokens)
    return round(min(overlap / len(question_tokens), 1.0), 3)


def evaluate_source_hit(sources: list, expected_sources: list):
    """
    Source Hit Rate: checks whether the retriever returned the expected
    source file among the retrieved chunks.
    Returns 1.0 if found, 0.0 if not, None for out-of-scope questions (N/A).
    """
    if not expected_sources:
        return None

    sources_lower = [os.path.basename(s).lower() for s in sources]
    expected_lower = [e.lower() for e in expected_sources]
    hit = any(exp in src for src in sources_lower for exp in expected_lower)
    return 1.0 if hit else 0.0


def evaluate_correct_behavior(answer: str, in_scope: bool) -> bool:
    """
    Correct Behavior: validates that the system responds to in-scope questions
    and politely refuses out-of-scope ones.
    Returns True if the behavior is correct.
    """
    refusal_keywords = [
        "désolé", "sorry", "pas d'information", "no information",
        "n'ai pas", "don't have", "reformuler", "hors"
    ]
    is_refusal = any(kw in answer.lower() for kw in refusal_keywords)
    return is_refusal if not in_scope else not is_refusal




def main():
    print("=" * 60)
    print("  ShopVite RAG — Quantitative Evaluation")
    print(f"  Stop words: {len(STOP_WORDS)} tokens loaded via nltk (FR + EN)")
    print("=" * 60)

    print("\nInitializing RAG pipeline...")
    try:
        qa_chain = create_rag_chain()
        print("Pipeline ready.\n")
    except Exception as e:
        print(f"Initialization error: {e}")
        return

    results = []

    for i, item in enumerate(EVALUATION_DATA):
        question = item["question"]
        ground_truth = item["ground_truth"]
        expected_sources = item["expected_sources"]
        in_scope = item["in_scope"]

        scope_label = "✅ in-scope" if in_scope else "🚫 out-of-scope"
        print(f"[{i+1:02d}/{len(EVALUATION_DATA)}] {scope_label} — {question}")

        try:
            result = qa_chain.invoke({"question": question})

            parsed = result.get("result", {})
            answer = parsed.get("answer", "") if isinstance(parsed, dict) else str(parsed)
            source_docs = result.get("source_documents", [])
            sources = list(set(
                doc.metadata.get("source", "unknown") for doc in source_docs
            ))

            faithfulness = evaluate_faithfulness(answer, ground_truth)
            relevancy = evaluate_relevancy(answer, question)
            source_hit = evaluate_source_hit(sources, expected_sources)
            correct_behavior = evaluate_correct_behavior(answer, in_scope)

            results.append({
                "Question": question,
                "In Scope": in_scope,
                "Ground Truth": ground_truth,
                "Answer": answer[:200] + "..." if len(answer) > 200 else answer,
                "Sources Retrieved": ", ".join(sources) if sources else "—",
                "Expected Sources": ", ".join(expected_sources) if expected_sources else "N/A",
                "Faithfulness": faithfulness,
                "Relevancy": relevancy,
                "Source Hit Rate": source_hit if source_hit is not None else "N/A",
                "Correct Behavior": correct_behavior,
            })

            print(f"         → Faithfulness: {faithfulness:.2f} | Relevancy: {relevancy:.2f} | "
                  f"Source Hit: {source_hit if source_hit is not None else 'N/A'} | "
                  f"Behavior OK: {correct_behavior}")

        except Exception as e:
            print(f"         ❌ Error: {e}")
            results.append({
                "Question": question,
                "In Scope": in_scope,
                "Ground Truth": ground_truth,
                "Answer": f"ERROR: {e}",
                "Sources Retrieved": "—",
                "Expected Sources": ", ".join(expected_sources) if expected_sources else "N/A",
                "Faithfulness": 0.0,
                "Relevancy": 0.0,
                "Source Hit Rate": 0.0 if in_scope else "N/A",
                "Correct Behavior": False,
            })

    # --- Results ---
    df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("  DETAILED RESULTS")
    print("=" * 60)
    print(df[["Question", "Faithfulness", "Relevancy", "Source Hit Rate", "Correct Behavior"]].to_string(index=False))

    in_scope_df = df[df["In Scope"] == True]
    out_scope_df = df[df["In Scope"] == False]
    source_hit_vals = [v for v in df["Source Hit Rate"] if isinstance(v, float)]

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Total questions         : {len(df)}")
    print(f"  In-scope questions      : {len(in_scope_df)}")
    print(f"  Out-of-scope questions  : {len(out_scope_df)}")
    print(f"  Avg Faithfulness        : {in_scope_df['Faithfulness'].mean():.2f}")
    print(f"  Avg Answer Relevancy    : {in_scope_df['Relevancy'].mean():.2f}")
    print(f"  Source Hit Rate         : {sum(source_hit_vals)/len(source_hit_vals):.2f}" if source_hit_vals else "  Source Hit Rate         : N/A")
    print(f"  Correct Behavior        : {df['Correct Behavior'].mean()*100:.0f}%")
    print("=" * 60)

    os.makedirs("eval", exist_ok=True)
    output_path = "eval/evaluation_results.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n  Results saved → {output_path}")


if __name__ == "__main__":
    main()