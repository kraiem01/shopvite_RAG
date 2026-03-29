# RAG Evaluation

This directory contains tools for quantitative evaluation of the RAG-based FAQ assistant. The evaluation assesses the system's performance on a set of predefined questions using custom metrics.

## Files
- `evaluate_rag.py`: Python script that loads the RAG chain, evaluates it on 10 sample questions, computes faithfulness and relevancy scores, and generates a results table.
- `evaluation_results.csv`: (Generated) CSV file containing the evaluation results for further analysis.


## Metrics
The script uses four custom metrics based on word overlap:
- **Faithfulness**: Measures how closely the generated answer matches the ground truth answer (scale: 0.0 to 1.0). Higher scores indicate better factual alignment.
- **Relevancy**: Measures how well the answer addresses the input question (scale: 0.0 to 1.0). Higher scores indicate better relevance.
- **Source Hit Rate**: Checks whether the retriever returned the expected source file among the retrieved chunks. A score of 1.0 means the correct document was found. Marked N/A for out-of-scope questions.
- **Correct Behavior**: Validates the overall system behavior: in-scope questions must receive an answer, out-of-scope questions must receive a polite refusal. This is a direct indicator of prompt engineering robustness. 

These are simple heuristics; for production, consider advanced frameworks like RAGAS.

## How to Run

 `python eval/evaluate_rag.py`




