import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

# --- CONFIGURATION ---
HF_TOKEN = st.secrets["HUGGINGFACE_API_KEY"]

st.header("🤖 Système RAG Moderne (LangChain v0.3+)")

# --- BARRE LATÉRALE ---
with st.sidebar:
    st.title("📚 Documents")
    files = st.file_uploader("Télécharger PDF", type="pdf", accept_multiple_files=True)

if files:
    # 1. Extraction et Chunking
    text = ""
    for file in files:
        pdf_reader = PdfReader(file)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_text(text)

    # 2. Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_bdd = FAISS.from_texts(chunks, embeddings)

    # --- LOGIQUE DE GÉNÉRATION ---
    user_query = st.text_input("Posez votre question :")

    if user_query:
        # A. Modèle ✅ Sans ChatHuggingFace
        llm = HuggingFaceEndpoint(
        repo_id="google/gemma-2-9b-it",
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.1,
        max_new_tokens=512,
        provider="hf-inference",
    )

        # B. Prompt simple (PromptTemplate, pas ChatPromptTemplate)
        prompt = PromptTemplate.from_template(
            "Tu es un assistant expert en NLP. "
            "Utilise exclusivement le contexte fourni pour répondre. "
            "Si la réponse n'est pas dans le contexte, dis que tu ne sais pas.\n\n"
            "Contexte : {context}\n\n"
            "Question : {input}\n\n"
            "Réponse :"
        )

        # C. Chaîne RAG LCEL
        retriever = vector_bdd.as_retriever()

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {
                "context": retriever | format_docs,
                "input": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        with st.spinner("Analyse en cours..."):
            answer = rag_chain.invoke(user_query)

        st.subheader("Réponse :")
        st.write(answer)