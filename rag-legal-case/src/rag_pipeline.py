import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# STEP 1: Load documents
documents = []
for file in os.listdir("data"):
    loader = TextLoader(os.path.join("data", file))
    documents.extend(loader.load())

# STEP 2: Split
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

# STEP 3: Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# STEP 4: Vector DB
db = FAISS.from_documents(docs, embeddings)

# STEP 5: Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# STEP 6: LLM
from langchain_groq import ChatGroq

llm = ChatGroq(
    api_key=os.getenv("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"),
    model_name="llama3-70b-8192",
    temperature = 0
)

# 🔥 CUSTOM RAG FUNCTION (no RetrievalQA)
def ask_question(query):
    relevant_docs = retriever.invoke(query)
    
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    prompt = f"""
    Answer the question based ONLY on the context below.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = llm.invoke(prompt)
    return response.content.strip()


# RUN LOOP
if __name__ == "__main__":
    while True:
        q = input("\nAsk Question (type exit): ")
        if q.lower() == "exit":
            break
        print("Answer:", ask_question(q))