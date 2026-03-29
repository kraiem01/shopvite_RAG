import os
from typing import Any
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

DB_PATH = "vectorstores/db/"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama-3.3-70b-versatile"  

# --- PROMPT ENGINEERING (CRITICAL PART) ---
PROMPT_TEMPLATE = """
Tu es un assistant e-commerce professionnel, concis et serviable pour la boutique "ShopVite".
Ta mission est de répondre aux questions des clients en te basant EXCLUSIVEMENT sur le contexte suivant.
Ne réponds JAMAIS à une question si l'information n'est pas dans le contexte.

Contexte:
{context}

Question: {question}

Instructions de réponse:
1. Réfléchis étape par étape (Chain-of-Thought) :
   - Vérifie si la question est liée à l'e-commerce (produits, retours, livraison, etc.).
   - Recherche les informations pertinentes dans le contexte fourni.
   - Si l'information est trouvée, formule une réponse claire et directe.
   - Si l'information n'est pas trouvée, prépare un message d'excuse poli.

2. Réponds UNIQUEMENT en JSON valide avec le format exact suivant (sans backticks, sans markdown) :
   {{"answer": "La réponse claire ou le message d'excuse", "sources": ["liste des noms de fichiers sources ou [] pour hors-scope"], "confidence": "high|medium|low"}}

3. Règles spécifiques :
   - Commence la réponse par "Selon les informations disponibles, ..." si l'info est trouvée.
   - Pour les questions hors-scope : "Je suis désolé, mais je n'ai pas d'information à ce sujet dans les documents fournis. Pourriez-vous reformuler votre question ou poser une question sur nos produits, nos politiques de retour ou de livraison ?" et utilise "sources": [], "confidence": "low".
   - Pour les questions in-scope : Identifie les sources dans le contexte (noms de fichiers) et liste-les dans "sources".
   - Ne mentionne jamais le "contexte" dans la réponse.
   - Assigne "confidence" : "high" si sources trouvées et réponse positive, "low" sinon.

   Règles de rédaction :
- Ne mentionne jamais le mot "contexte".
- Ne fais aucune supposition.
- Ne complète pas avec des connaissances générales.
- Ne pose pas de question de suivi.
- Réponds en français.
- Sois professionnel, utile et concis.

Niveau de confiance :
- "high" : l’information répond directement et clairement à la question.
- "medium" : l’information est partielle mais suffisamment pertinente pour répondre prudemment.
- "low" : l’information est absente, insuffisante, ambiguë, ou la question est hors périmètre.

Exemple :
Question: Quelle est la politique de retour ?
Réponse JSON: {{"answer": "Selon les informations disponibles, vous disposez de 30 jours pour retourner un produit.", "sources": ["politique_retour.txt"], "confidence": "high"}}

Réponse JSON:
"""


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain() -> Any:
    """
    Creates the complete RAG chain for the chatbot using LCEL with Groq LLM.

    Returns:
        Runnable: The configured LCEL chain.

    Raises:
        ValueError: If required environment variables or vector store are missing.
    """
    # Check for Groq API key
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please set it in your .env file.")

    # Load the embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"}
    )

    # Load the persisted vector store
    if not os.path.exists(DB_PATH):
        raise ValueError(f"Vector store not found at {DB_PATH}. Please run ingestion.py first.")

    vector_db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    # Create the retriever — top 3 most relevant chunks
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # Create the LLM with Groq (fast inference, free tier available)
    llm = ChatGroq(
        model=LLM_MODEL_NAME,
        groq_api_key=groq_api_key,
        temperature=0.1,
    )

    # Create the prompt from the template
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    # --- LCEL chain ---
    # Input: {"question": "..."}
    # Step 1: retrieve docs AND keep question text in parallel
    # Step 2: feed context + question into prompt → LLM → parse JSON
    # Step 3: bundle parsed result with source docs for api.py

    def retrieve_and_format(inputs: dict) -> dict:
        """Retrieve relevant chunks and format them as context string."""
        question = inputs["question"]
        docs = retriever.invoke(question)
        return {
            "context": format_docs(docs),
            "question": question,
            "source_documents": docs,
        }

    rag_chain = (
        RunnableLambda(retrieve_and_format)
        | RunnableParallel(
            result=(
                RunnableLambda(lambda x: {"context": x["context"], "question": x["question"]})
                | prompt
                | llm
                | JsonOutputParser()
            ),
            source_documents=RunnableLambda(lambda x: x["source_documents"]),
        )
    )

    return rag_chain