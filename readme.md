# North Human Solutions - E-Commerce FAQ Assistant

This project is a technical evaluation for the Junior AI role. It's a RAG-based FAQ assistant for a fictional e-commerce store, "ShopVite".

## Project Structure

The repository is organized as follows:

- **`src/`**: Core application code.
  - `api.py`: FastAPI application defining the REST API endpoints (`/health`, `/ask`). Handles requests, invokes the RAG chain, and returns structured responses (answer, sources, confidence).
  - `pipeline.py`: Defines the RAG pipeline using LangChain. Includes prompt engineering, LLM integration (Groq), vector store loading, and chain creation with memory.
  - `ingestion.py`: Script for data ingestion. Loads documents from Hugging Face datasets and local files, chunks them, generates embeddings, and stores in ChromaDB.
  - `__init__.py`: Marks the directory as a Python package.

- **`data/`**: Directory for local data sources.
  - `Ecommerce_FAQ_Chatbot_dataset.json`: JSON file with e-commerce FAQs for ingestion.
  

- **`eval/`**: Evaluation tools.
  - `evaluate_rag.py`: Script for quantitative evaluation of the RAG system using custom metrics (faithfulness, relevancy) on sample questions.
  - `README.md`: Instructions for running evaluations.
  - `evaluation_results.csv`: (Generated) CSV file with evaluation results.

- **`vectorstores/db/`**: (Generated) Persistent storage for ChromaDB vector database containing embedded document chunks.

- **`demo.ipynb`**: Jupyter notebook for testing the API with sample questions.

- **`reflection.md`**: Detailed reflection on prompt engineering, system limitations, and future improvements.

- **`requirements.txt`**: List of Python dependencies (e.g., langchain, fastapi, chromadb).

- **`Dockerfile`**: Instructions for building a Docker container with the application.

- **`rag_pipeline.png`**: Diagram illustrating the RAG architecture.

- **`.env`**: (Not committed) Environment file for API keys (e.g., GROQ_API_KEY).

- **`readme.md`**: This file.

## Architecture

The application follows a classic RAG (Retrieval-Augmented Generation) pipeline.

```
+-----------+     +------------------+     +-----------------+     +-----------------+     +---------+
| Documents | --> | Ingestion/Chunking | --> | Vector Store (ChromaDB) | --> | Retriever | --> |   LLM   | --> | Answer  |
| (data/)   |     | (ingestion.py)   |     +-----------------+     | (pipeline.py) |     | (Groq)  |     +---------+
+-----------+     +------------------+             ^                     |               ^
                                                     |                     |               |
                                                     +---------------------+---------------+
                                                              |
                                                           Question
```

![alt text](rag_pipeline.png)

### Tech Stack Justification

- **LangChain**: Chosen for its comprehensive toolkit that simplifies building RAG pipelines, from document loading to chaining prompts and models.
- **Groq**: Used as the LLM provider for fast inference with hosted models (e.g., llama3-70b-8192), offering high-performance API-based access without local deployment. Ensures low latency and scalability.
- **Sentence Transformers (all-MiniLM-L6-v2)**: Embedding model for generating vector representations of text. This lightweight, efficient model (384 dimensions) provides high-quality embeddings for semantic search, balancing performance and speed.
- **ChromaDB**: A lightweight, file-based vector store that is easy to set up and persist, perfect for a project of this scale.
- **FastAPI**: A high-performance Python web framework for building APIs, chosen for its speed, automatic documentation, and Pydantic-based data validation.
- **Docker**: Used for containerization, ensuring the application is reproducible and easy to deploy in any environment.

## Setup & Run

### Local Setup (Recommended for Development)
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set Up Environment**:
   - Copy `.env.example` to `.env`.
   - Add your `GROQ_API_KEY` to `.env`.

3. **Ingest Data**:
   ```bash
   python src/ingestion.py
   ```

4. **Run the API**:
   ```bash
   uvicorn src.api:app --reload
   ```

The API will be available at `http://127.0.0.1:8000`.

### Docker Setup (For Production)
**Prerequisites:** Docker must be installed.

1. **Build the Docker image**:
   ```bash
   docker build -t faq-assistant .
   ```

2. **Run the Docker container**:
   ```bash
   docker run -p 8000:8000 faq-assistant
   ```

The API will be available at `http://localhost:8000`.

## API Usage

You can access the auto-generated documentation at `http://127.0.0.1:8000/docs`.

### Endpoints
- `GET /health`: Check if the service is running.
- `POST /ask`: Submit a question and receive an answer with sources and confidence.

Example request:
```json
{
  "question": "What is the return policy?"
}
```

## Evaluation

To evaluate the RAG system:
```bash
PYTHONPATH=. python eval/evaluate_rag.py
```

This runs custom metrics (faithfulness, relevancy) on 10 sample questions and saves results to `eval/evaluation_results.csv`. See `eval/README.md` for details.

### /ask Endpoint

**Request (`POST`):**

```bash
curl -X 'POST' \
  'http://localhost:8000/ask' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "Quelle est votre politique de retour ?"
}'
```

**Expected Response:**

```json
{
  "answer": "Selon les informations disponibles, notre politique de retour est de 30 jours pour tous les produits.",
  "sources": [
    "politique_de_retour.txt"
  ],
  "confidence": "high"
}
```