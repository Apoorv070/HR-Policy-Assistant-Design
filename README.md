# HR Policy Assistant: RAG System Architecture

## Overview

This document outlines the system architecture for an HR Policy Assistant designed to answer employee questions by retrieving relevant information from company policy documents. The system uses Retrieval-Augmented Generation (RAG) to provide accurate, source-based responses to queries like "What is the maternity leave policy?" from a 50-page HR policy PDF.

## System Architecture Diagram

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│                 │     │                 │     │                 │     │                 │
│  PDF Document   │────▶│    Ingestion    │────▶│     Storage     │────▶│    Retrieval    │
│                 │     │                 │     │                 │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
                                                                               │
                                                                               │
                                                                               ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│                 │     │                 │     │                 │     │                 │
│  User Interface │◀────│  Final Response │◀────│    Synthesis    │◀────│  Query Context  │
│                 │     │                 │     │                 │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
```

## 1. Ingestion Process

### PDF Parsing

For parsing the 50-page PDF document, we'll use **PyPDF2**, a robust Python library for working with PDF files:

```python
import PyPDF2

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    text = ""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            text += page.extract_text() + "\n\n"
    return text
```

### Text Chunking

After extracting the text, we'll chunk it using a sliding window approach with a 500-token overlap to maintain context between chunks:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_text(text):
    """Split text into chunks with overlap."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Approximately 1000 tokens per chunk
        chunk_overlap=500,  # 500 token overlap between chunks
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks
```

**Rationale for Chunking Strategy:**
- **Chunk Size (1000 tokens)**: Large enough to capture complete policy sections
- **Overlap (500 tokens)**: Substantial overlap ensures context continuity between chunks
- **Recursive Splitting**: Respects natural document boundaries like paragraphs and sections

## 2. Storage: Vector Database

For our vector database, we'll use **Pinecone** for the following reasons:

1. **Scalability**: Efficiently handles millions of vectors with consistent query performance
2. **Low Latency**: Provides fast query responses (<100ms), essential for real-time HR policy questions
3. **Managed Service**: Reduces operational overhead with automatic scaling and maintenance
4. **Metadata Filtering**: Allows filtering by metadata (e.g., policy section, last updated date)
5. **Hybrid Search**: Supports both semantic and keyword search for better retrieval accuracy

```python
import pinecone
from sentence_transformers import SentenceTransformer

# Initialize embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize Pinecone
pinecone.init(api_key="YOUR_API_KEY", environment="YOUR_ENVIRONMENT")

# Create or connect to index
index_name = "hr-policy-assistant"
if index_name not in pinecone.list_indexes():
    pinecone.create_index(
        name=index_name,
        dimension=embedding_model.get_sentence_embedding_dimension(),
        metric="cosine"
    )
index = pinecone.Index(index_name)

def store_chunks(chunks):
    """Embed and store text chunks in Pinecone."""
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        ids = [f"chunk_{i+j}" for j in range(len(batch))]
        embeddings = embedding_model.encode(batch).tolist()
        metadata = [{"text": chunk, "source": "HR Policy Document"} for chunk in batch]
        
        vectors = list(zip(ids, embeddings, metadata))
        index.upsert(vectors=vectors)
```

## 3. Retrieval Process

The retrieval process uses semantic search to find the most relevant policy sections based on the employee's query:

```python
def retrieve_relevant_chunks(query, top_k=3):
    """Retrieve the most relevant chunks for a given query."""
    # Embed the query
    query_embedding = embedding_model.encode(query).tolist()
    
    # Search Pinecone index
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    # Extract and return the text chunks
    contexts = [match['metadata']['text'] for match in results['matches']]
    return contexts
```

**Similarity Search Process:**

1. **Query Embedding**: Convert the user's question into a vector using the same embedding model used during ingestion
2. **Vector Similarity**: Calculate cosine similarity between the query vector and all document vectors
3. **Top-K Selection**: Retrieve the top 3 most similar chunks
4. **Context Assembly**: Combine retrieved chunks to form the context for the LLM

**Hybrid Search Enhancement:**
For improved accuracy, we implement hybrid search combining semantic similarity with BM25 keyword matching:

```python
from rank_bm25 import BM25Okapi
import numpy as np

def hybrid_search(query, top_k=3, alpha=0.7):
    """Hybrid search combining vector similarity and BM25 keyword matching."""
    # Semantic search
    query_embedding = embedding_model.encode(query).tolist()
    semantic_results = index.query(
        vector=query_embedding,
        top_k=top_k*2,  # Get more results for reranking
        include_metadata=True
    )
    
    # Extract texts for BM25
    candidate_texts = [match['metadata']['text'] for match in semantic_results['matches']]
    candidate_ids = [match['id'] for match in semantic_results['matches']]
    
    # BM25 keyword search
    tokenized_corpus = [text.split() for text in candidate_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # Normalize scores
    semantic_scores = np.array([match['score'] for match in semantic_results['matches']])
    semantic_scores = (semantic_scores - semantic_scores.min()) / (semantic_scores.max() - semantic_scores.min())
    bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-6)
    
    # Combine scores
    combined_scores = alpha * semantic_scores + (1 - alpha) * bm25_scores
    
    # Get top-k results
    top_indices = combined_scores.argsort()[-top_k:][::-1]
    top_contexts = [candidate_texts[i] for i in top_indices]
    
    return top_contexts
```

## 4. Synthesis: System Prompt for LLM

```
You are an HR Policy Assistant tasked with answering employee questions about company policies.

CONTEXT INFORMATION:
{context}

INSTRUCTIONS:
1. Answer the employee's question ONLY using information from the provided context.
2. If the exact answer is not in the context, respond with: "I don't have enough information to answer that question. Please contact HR for more details."
3. Do not use prior knowledge about HR policies or make assumptions beyond what is stated in the context.
4. Always cite the specific section of the policy document where you found the information.
5. Format your response in a professional, helpful tone appropriate for an HR assistant.
6. If the policy has specific eligibility requirements, time periods, or procedures, include these details in your answer.
7. Keep your answer concise and directly relevant to the question asked.

EMPLOYEE QUESTION:
{question}

YOUR RESPONSE:
```

**Key Features of the System Prompt:**

1. **Context Restriction**: Forces the LLM to only use information from retrieved chunks
2. **Source Citation**: Requires explicit citation of policy sections
3. **Knowledge Boundaries**: Prevents hallucination by prohibiting use of prior knowledge
4. **Graceful Fallback**: Provides a clear response when information is insufficient
5. **Format Guidance**: Ensures consistent, professional tone in responses

## Implementation Workflow

1. **Document Ingestion**:
   - Parse the 50-page HR policy PDF using PyPDF2
   - Chunk the text with 500-token overlap using RecursiveCharacterTextSplitter
   - Embed chunks using SentenceTransformer
   - Store vectors and metadata in Pinecone

2. **Query Processing**:
   - Receive employee question (e.g., "What is the maternity leave policy?")
   - Embed the question using the same embedding model
   - Perform hybrid search to retrieve relevant policy chunks
   - Assemble retrieved chunks into context

3. **Response Generation**:
   - Insert context and question into the system prompt template
   - Send to LLM for response generation
   - Present the answer to the employee with proper citations

## Conclusion

This HR Policy Assistant architecture provides a robust solution for answering employee questions about company policies. By combining efficient PDF parsing, strategic text chunking, scalable vector storage, and hybrid retrieval with a carefully crafted system prompt, the system delivers accurate, source-based responses while avoiding hallucinations or incorrect information.
