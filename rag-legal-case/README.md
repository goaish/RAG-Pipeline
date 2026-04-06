# RAG System - Legal Case Study

## Domain
This project is based on the legal case:
Shreya Singhal v. Union of India (2015)

## Dataset
Custom dataset of 7 documents covering:
- Background
- Section 66A
- Arguments
- Judgment
- Impact

## RAG Pipeline
- Chunk size: 500
- Embedding: sentence-transformers (MiniLM)
- Vector DB: FAISS
- Retriever: Top-3 chunks

## Evaluation Framework
- Metric: Cosine similarity
- Threshold: 0.7
- Dataset: 12 questions

## Results
Accuracy: ~70–85%

## Challenges
- Small dataset caused incomplete answers
- Chunk tuning required

## How to Run

```bash
python src/rag_pipeline.py
python src/evaluate.py