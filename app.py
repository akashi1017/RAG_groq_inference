import os
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_groq import ChatGroq
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

from htmlTemplates import css, bot_template, user_template

# PDF Processing
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            reader = PdfReader(pdf)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        except Exception as e:
            st.warning(f"Error reading PDF {pdf.name}: {str(e)}")
    return text


def get_text_chunks(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_text(text)


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(text_chunks, embeddings)


# LangChain Conversation Chain with Groq 

def get_conversation_chain(vectorstore, model_name):
    """Create conversation chain using Groq with current models"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("Please set GROQ_API_KEY in .env")
        st.info("API key from: https://console.groq.com/keys")
        return None

    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=model_name,
            temperature=0.3,
        )

        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )

        chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            memory=memory,
            return_source_documents=False,
        )
        
        return chain
        
    except Exception as e:
        st.error(f"Error creating conversation chain: {str(e)}")
        import traceback
        with st.expander("Show error details"):
            st.code(traceback.format_exc())
        return None


# Streamlit UI 

def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.error("Please upload and process PDFs first.")
        return

    try:
        with st.spinner("Thinking..."):
            response = st.session_state.conversation({"question": user_question})
            st.session_state.chat_history = response["chat_history"]

        for i, message in enumerate(st.session_state.chat_history):
            if i % 2 == 0:
                st.write(
                    user_template.replace("{{MSG}}", message.content),
                    unsafe_allow_html=True,
                )
            else:
                st.write(
                    bot_template.replace("{{MSG}}", message.content),
                    unsafe_allow_html=True,
                )
                
    except Exception as e:
        st.error(f"Error: {str(e)}")
        import traceback
        with st.expander("Show error details"):
            st.code(traceback.format_exc())


# Main App

def main():
    load_dotenv()

    st.set_page_config(
        page_title="Chat with multiple PDFs",
        page_icon="📚",
        layout="wide",
    )

    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.header("Chat with multiple PDFs 📚")
    st.caption("Powered by Groq ⚡")

    # Check for API key
    if os.getenv("GROQ_API_KEY"):
        st.sidebar.success("Groq API key detected")
    else:
        st.sidebar.error("Groq API key not found")
        st.sidebar.info("Get free API key: https://console.groq.com/keys")

    user_question = st.text_input("Ask a question about your documents")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Settings")
        
        # Model selection
        model_choice = st.selectbox(
            "Choose Model:",
            [
                "llama-3.3-70b-versatile",  
                "llama-3.1-8b-instant",
                "mixtral-8x7b-32768",        
                "gemma2-9b-it",              
            ],
            index=0,
            help="llama-3.3-70b is the newest and best model"
        )
        
        st.session_state.selected_model = model_choice
        
        st.subheader("Your documents")

        pdf_docs = st.file_uploader(
            "Upload PDFs and click Process",
            accept_multiple_files=True,
            type=["pdf"],
        )

        if st.button("Process", type="primary"):
            if not pdf_docs:
                st.error("Upload at least one PDF")
                return

            try:
                with st.spinner("Reading PDFs..."):
                    raw_text = get_pdf_text(pdf_docs)

                if not raw_text.strip():
                    st.error("No extractable text found")
                    return

                with st.spinner("Creating text chunks..."):
                    text_chunks = get_text_chunks(raw_text)
                st.info(f"{len(text_chunks)} chunks created")

                with st.spinner("Creating embeddings..."):
                    vectorstore = get_vectorstore(text_chunks)

                with st.spinner(f"Setting up Groq with {model_choice}..."):
                    st.session_state.conversation = get_conversation_chain(
                        vectorstore, 
                        model_choice
                    )

                if st.session_state.conversation:
                    st.success(f"Ready with {model_choice}! Ask questions about your PDFs.")
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
                import traceback
                with st.expander("Show error details"):
                    st.code(traceback.format_exc())


if __name__ == "__main__":
    main()