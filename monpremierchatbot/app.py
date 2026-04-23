import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOpenAI
from langchain.chains.question_answering import load_qa_chain

OPENAI_API_KEY = "ICI VOUS METTEZ VOTRE KEY OPENAI"

# Interface utilisateur
st.header("Chatbot intelligent avec IA générative")
with st.sidebar:
    st.title("Vos documents")
    files = st.file_uploader("Télécharger un fichier PDF", type="pdf",accept_multiple_files=True)

if files:
    st.write("Fichier(s) téléversé(s) avec succès!")
    for file in files:
        st.write(f"- {file.name}")
else:
    st.write("Veuillez téléverser un fichier pdf pour commencer !")

if files:
    # Extraction du texte du PDF
    text = ""
    for file in files:
        pdf_reader = PdfReader(file)

        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
            else:
                st.warning(f"Le fichier '{file.name}' contient une ou plusieurs pages nom extractable!")

    # Division du texte en chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=1200,
        chunk_overlap=100,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    # Génération des embedding

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Création de la base de données FAISS
    vector_bdd = FAISS.from_texts(chunks, embeddings)

    #Champ pour poser une question

    user_query = st.text_input("Posez votre question ICI")

    #Recherche des chunks similaires à la question de l'utilisateur
    if user_query:
        all_results = vector_bdd.similarity_search(user_query)
        results = all_results[:4]
        #st.write(results)

        llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
            max_tokens=1000,
            model_name="gpt-3.5-turbo"
        )

        #Chargement de la chaine de question-réponse
        chain = load_qa_chain(llm, chain_type="stuff")

        response = chain.run(input_documents=results, question=user_query)

        #Affichage de la réponse à l'utilisateur
        st.write("Réponse générée:")
        st.write(response)

        #Fonctionnalité de téléchargement de la réponse
        st.download_button(
            label="Télécharger la réponse",
            data=response,
            file_name="reponse_chatbot.txt",
            mime="text/plain"
        )









