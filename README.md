#  RAG-Based Legal Question Answering System

##  Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline for answering legal queries using a custom dataset of legal texts. The system retrieves relevant context from stored documents and generates accurate answers using a Large Language Model (LLM).

---

# 1. Domain & Dataset

##  Domain

The chosen domain is **Legal टेक्स्ट / Cyber Law & Indian Legal Sections**, focusing on acts like:

* Information Technology Act
* Indian Penal Code (IPC)

##  Dataset

* Format: `.txt` files
* Location: `data/` folder
* Content: Legal sections, definitions, case descriptions

###  Example Dataset Entry

```
Section 66A of the Information Technology Act dealt with offensive messages.
It was struck down by the Supreme Court of India in 2015.
```

 The system ONLY answers based on this dataset (no internet knowledge).

---

#  2. RAG Pipeline Design

##  Pipeline Flow

```
User Query
   ↓
Retriever (FAISS)
   ↓
Top-K Relevant Chunks
   ↓
Prompt Construction
   ↓
LLM (Groq - LLaMA3)
   ↓
Final Answer
```

---

##  Design Choices

###  Chunking Strategy

* Method: `CharacterTextSplitter`
* Chunk Size: `500`
* Overlap: `50`

 Reason:

* Maintains context continuity
* Avoids losing meaning across chunks

---

###  Embedding Model

* Model: `sentence-transformers/all-MiniLM-L6-v2`

 Reason:

* Lightweight & fast
* Good semantic similarity performance
* Suitable for local CPU execution

---

###  Vector Store

* Tool: **FAISS (Facebook AI Similarity Search)**

 Reason:

* Fast nearest-neighbor search
* Efficient for medium-scale datasets

---

###  Retrieval Strategy

* Method: `Top-K Retrieval`
* K Value: `3`

 Reason:

* Balances relevance and noise
* Provides enough context without overloading LLM

---

###  LLM Choice

* Provider: Groq
* Model: `llama3-70b-8192`

 Reason:

* Fast inference
* Free tier available
* Good reasoning capability

---

#  3. Evaluation Framework

##  Goal

To measure how well the RAG system retrieves relevant context and generates accurate answers.

---

##  Metrics Used

### 1. Retrieval Accuracy

Measures whether correct document is retrieved.

**Formula:**

```
Relevant Docs Retrieved / Total Queries
```

---

### 2. Context Precision

Checks how much retrieved context is actually useful.

**Formula:**

```
Relevant Chunks / Total Retrieved Chunks
```

---

### 3. Answer Correctness (Manual)

Human evaluation based on:

* Accuracy
* Completeness
* Relevance

Scored as:

* 1 → Correct
* 0 → Incorrect

---

##  Sample Evaluation Results

| Query                | Retrieval | Answer  | Score |
| -------------------- | --------- | ------- | ----- |
| What is Section 66A? | yes         | yes       | 1     |
| IPC 420 meaning      | yes         | yes       | 1     |
| Cyber law punishment | no          | Partial   | 0.5   |

---

##  Observations

* High accuracy for direct questions
* Slight drop for vague queries
* Performance depends heavily on dataset quality

---

#  4. Challenges Faced

###  1. API Key Issues

* Incorrect environment variable usage
* Fixed using `os.getenv()` correctly

###  2. LangChain Version Issues

* Deprecated functions like:

  * `get_relevant_documents`
* Fixed using:

  * `retriever.invoke()`

###  3. Model Deprecation

* Old Groq model removed
* Updated to latest supported model

###  4. Data Limitations

* Limited dataset → limited answers

---

#  5. Lessons Learned

* RAG performance depends more on **data quality than model size**
* Proper chunking is critical
* Retrieval tuning improves results significantly
* API management & environment setup is crucial

---

#  How to Run

```bash
python src/rag_pipeline.py
```

---

#  Example Input / Output

### Input

```
What is Section 66A?
```

### Output

```
Section 66A dealt with offensive messages and was struck down by the Supreme Court in 2015.
```

---

#  Project Structure

```
rag-legal-case/
│── data/
│── src/
│   └── rag_pipeline.py
│── README.md
```


