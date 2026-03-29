### Detailed Justification for Prompt Engineering Choices

The prompt was designed as a "zero-shot agent" with explicit, rule-based instructions to enforce predictable, reliable, and safe LLM behavior. This approach minimizes hallucinations and ensures domain-specific accuracy, drawing from prompt engineering best practices.

**Key Design Decisions:**
- **Structured Format with Numbered Rules and Few-Shot Example**: Numbered rules provide a logical hierarchy for the LLM to follow, while a sample Q&A demonstrates the expected output, leveraging in-context learning for consistency (inspired by Brown et al., 2020).
- **Core Instructions**:
  - **Role Definition (`Tu es un assistant...`)**: Creates a professional e-commerce persona, enhancing relevance and tone (e.g., Shuster et al., 2021 on persona prompting).
  - **Context Grounding (`EXCLUSIVEMENT sur le contexte`)**: Prevents hallucinations by restricting responses to provided context, a critical guardrail in RAG systems (Lewis et al., 2020).
  - **Out-of-Scope Handling (`Si la réponse n'est pas dans le contexte...`)**: Ensures graceful failure for irrelevant queries, improving robustness and user trust.
  - **Source Citation (`[SOURCE: nom_du_fichier]`)**: Promotes transparency and verifiability, aligning with explainable AI principles.
  - **Chain-of-Thought Reasoning**: Encourages step-by-step thinking to improve logical coherence (Wei et al., 2022).
- **Example Inclusion**: A concrete Q&A example aids the LLM in understanding the format, reducing errors and aiding adaptation.

**Why This Approach?**: By integrating role-playing, guardrails, CoT, and examples, the prompt creates a "behavioral framework" that prioritizes safety and precision over creativity, making outputs more reliable for e-commerce applications.

### What I would do with more time

With more time, I would focus on improving the retrieval and evaluation stages.
- **Retrieval:** I would implement a re-ranking step. After retrieving the top `k` documents, a more powerful cross-encoder model would re-rank them for relevance before passing them to the LLM. This significantly improves the quality of the context.
- **Chunking Strategy:** I would experiment with semantic chunking instead of fixed-size chunking to ensure that context is not broken mid-sentence.
- **Evaluation:** I would build a more robust evaluation pipeline using a framework like RAGAs to quantitatively measure faithfulness, answer relevancy, and context recall over a larger, curated dataset of question-answer pairs.

### Identified Limitations of the current system

The primary limitation is the quality of the retriever. If the initial document retrieval fails to find the relevant chunks of text, the LLM has no chance of answering the question correctly, regardless of how good the prompt is. This is the classic "garbage in, garbage out" problem in RAG. The system's effectiveness is entirely dependent on the quality of the embeddings and the chunking strategy.