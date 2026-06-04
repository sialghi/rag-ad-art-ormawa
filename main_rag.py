import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# IMPORT BARU: Kita gunakan OpenAI wrapper untuk mengakses Groq!
from langchain_openai import ChatOpenAI

os.environ["GROQ_API_KEY"] = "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"

def buat_pipeline_rag():
    # 1. Load Dokumen
    loader = PyPDFLoader("AD ART Ormawa.pdf")
    documents = loader.load()
    
    # 2. Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Vector Store
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vector_db = FAISS.from_documents(chunks, embedding_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # 4. LLM (JALUR OPENAI KE SERVER GROQ)
    # Ini adalah implementasi dari dokumentasi yang kamu temukan
    llm = ChatOpenAI(
        api_key=os.environ.get("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.1-8b-instant", # Menggunakan model Llama generasi terbaru yang aktif
        temperature=0.0
    )
    
    # 5. Prompt
    template = """Anda asisten akademik. Jawab pertanyaan HANYA berdasarkan konteks dokumen AD ART Ormawa di bawah ini. Jika tidak ada di teks, bilang tidak tahu.
    KONTEKS: {context}
    PERTANYAAN: {question}
    JAWABAN:"""
    prompt = PromptTemplate.from_template(template)
    
    # 6. Chain
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain