
import os
import warnings
import logging
import streamlit as st
import pymupdf
import pytesseract

from PIL import Image
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# Load environment variables
load_dotenv()

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# Tesseract configuration
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="🤖"
)

st.title("🤖 PDF RAG CHATBOT")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(
        message["content"]
    )


# Load PDF and create vector database
@st.cache_resource
def get_vectorstore():

    pdf_name = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "reflexion.pdf"
    )

    if not os.path.exists(pdf_name):
        raise FileNotFoundError(
            f"PDF not found: {pdf_name}"
        )

    pdf = pymupdf.open(pdf_name)

    documents = []
    extracted_text = []

    # Extract text from every PDF page
    for page_number, page in enumerate(pdf):

        text = page.get_text("text").strip()

        # Use OCR for scanned pages
        if len(text) < 50:

            pix = page.get_pixmap(
                dpi=250,
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            text = pytesseract.image_to_string(
                image,
                lang="eng"
            ).strip()

        if text:

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "page": page_number + 1,
                        "source": "reflexion.pdf"
                    }
                )
            )

            extracted_text.append(text)

    total_pages = len(pdf)
    pdf.close()

    if not documents:
        raise ValueError(
            "No text extracted. Check PDF and Tesseract."
        )

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L12-v2"
    )

    # Create FAISS vector database
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return (
        vectorstore,
        total_pages,
        "\n".join(extracted_text)[:2000]
    )


# Custom RAG prompt
qa_prompt = PromptTemplate(
    template="""
You are a helpful PDF research assistant.

Answer the question using ONLY the following context from the PDF.

If the answer is not available in the context, clearly say:
"I could not find this information in the retrieved PDF content."

Do not make up information.

Context:
{context}

Question:
{question}

Answer in simple and clear language:
""",
    input_variables=["context", "question"]
)


# Chat input
prompt = st.chat_input("Ask a question about your PDF")

if prompt:

    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    try:

        groq_api_key = os.environ.get("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Check your .env file."
            )

        groq_chat = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="openai/gpt-oss-20b"
        )

        with st.spinner(
            "Extracting PDF text and creating embeddings..."
        ):

            vectorstore, page_count, extracted_text = (
                get_vectorstore()
            )

        st.success(
            f"PDF processed successfully! Total pages: {page_count}"
        )

        # Create RetrievalQA chain
        chain = RetrievalQA.from_chain_type(
            llm=groq_chat,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_kwargs={"k": 5}
            ),
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": qa_prompt
            }
        )

        with st.spinner(
            "Searching PDF and generating answer..."
        ):

            result = chain.invoke({
                "query": prompt
            })

        response = result["result"]

        st.chat_message("assistant").markdown(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        # Display retrieved sources
        with st.expander("View retrieved PDF content"):

            for i, doc in enumerate(
                result["source_documents"]
            ):

                page_number = doc.metadata.get(
                    "page", "Unknown"
                )

                st.write(
                    f"Source {i+1} - Page {page_number}"
                )

                st.write(doc.page_content)

        # Display extracted text
        with st.expander("Check extracted PDF text"):
            st.write(extracted_text)

    except Exception as e:

        st.error(f"Error: {str(e)}")
