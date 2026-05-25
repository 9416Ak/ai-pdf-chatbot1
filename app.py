import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

# =====================================
# Configure Gemini API
# =====================================

genai.configure(api_key="AIzaSyDtr56bz4T10nHAPl8nJ8gmHzMNqfl1d2w")

# =====================================
# Extract text from PDF
# =====================================

def get_pdf_text(pdf_file):

    text = ""

    pdf_reader = PdfReader(pdf_file)

    for page in pdf_reader.pages:

        extracted_text = page.extract_text()

        if extracted_text:
            text += extracted_text

    return text

# =====================================
# Split text into chunks
# =====================================

def get_text_chunks(text):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    return chunks

# =====================================
# Create vector store
# =====================================

def create_vector_store(text_chunks):

    if not text_chunks:
        st.error("No text found in PDF.")
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_texts(
        text_chunks,
        embedding=embeddings
    )

    return vector_store

# =====================================
# Ask question
# =====================================

from openai import OpenAI

def ask_question(user_question, vector_store):

    docs = vector_store.similarity_search(user_question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")

    completion = client.chat.completions.create(
        model="openai/gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "Answer questions using the provided PDF context."
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {user_question}
                """
            }
        ]
    )

    return completion.choices[0].message.content

# =====================================
# Main App
# =====================================

def main():

    st.set_page_config(
        page_title="AI PDF Chatbot"
    )

    st.header("AI PDF Chatbot")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type="pdf"
    )

    if uploaded_file:

        with st.spinner("Reading PDF..."):

            raw_text = get_pdf_text(uploaded_file)

            if not raw_text.strip():
                st.error("Could not extract text from PDF.")
                return

            text_chunks = get_text_chunks(raw_text)

            vector_store = create_vector_store(
                text_chunks
            )

        if vector_store:

            st.success(
                "PDF processed successfully!"
            )

            user_question = st.text_input(
                "Ask a question from your PDF"
            )

            if user_question:

                with st.spinner("Thinking..."):

                    try:

                        answer = ask_question(
                            user_question,
                            vector_store
                        )

                        st.write("### Answer")
                        st.write(answer)

                    except Exception as e:

                        st.error(
                            f"Error: {str(e)}"
                        )

# =====================================
# Run App
# =====================================

if __name__ == "__main__":
    main()