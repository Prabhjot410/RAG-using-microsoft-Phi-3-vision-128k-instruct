# Multimodal Retrieval-Augmented Generation (RAG) Assignment

## Description

This project implements a **multimodal Retrieval-Augmented Generation (RAG) pipeline** using text and images extracted from PDFs. It demonstrates how to:

- Extract text and images from a PDF document.
- Embed text and images using **Jina-CLIP**.
- Store embeddings in a **ChromaDB** persistent vector store.
- Retrieve relevant text and image chunks given a query.
- Generate answers using **Phi-3 Vision**, combining both text and image information.

The pipeline is demonstrated on the paper *“Attention is All You Need”*.

---

## Requirements

- Python 3.10+
- PyTorch
- Transformers
- ChromaDB
- PyMuPDF (`fitz`)
- Pillow (`PIL`)
- NumPy
- Requests

Optional (for GPU acceleration):

- CUDA-enabled GPU

---

## Setup Instructions

1. Open the provided Colab notebook in Google Colab.
2. Install required dependencies if prompted.
3. Ensure your runtime is set to **GPU** for faster embeddings and generation.
4. Run each cell sequentially.

---

## How to Run

### 1. Build the index
```python
from your_module import build_index, PDF_PATH, jina_model

client, coll, all_docs, images = build_index(PDF_PATH)
```
### 2. Retrieve relevant text and images
```python
from your_module import retrieve_similar_multimodal

query = "Explain the Transformer architecture"
retrieved_texts, retrieved_images = retrieve_similar_multimodal(
    query, jina_model, coll, top_k=3, all_images=images
)
context = "\n\n".join(retrieved_texts)
```
### 3. Generate a response
```python
from your_module import generate_response

answer = generate_response(context, query, images=retrieved_images)
print(answer)
```
