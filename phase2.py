
import warnings
import logging
import streamlit as st
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load .env file
load_dotenv()

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

st.title("RAG CHATBOT")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])

prompt = st.chat_input("Pass your prompt here")

if prompt:
    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Define prompt template
    groq_sys_prompt = ChatPromptTemplate.from_template("""
    You are very smart at everything and always give the best,
    most accurate and precise answers.

    Answer the following Question: {user_prompt}

    Start the answer directly. No small talk please.
    """)

    # Initialize Groq model
    model = "openai/gpt-oss-20b"

    groq_api_key = os.environ.get("GROQ_API_KEY")

    if not groq_api_key:
        st.error("GROQ_API_KEY is missing. Please check your .env file.")
    else:
        groq_chat = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=model
        )

        chain = groq_sys_prompt | groq_chat | StrOutputParser()

        response = chain.invoke({
            "user_prompt": prompt
        })

        st.chat_message("assistant").markdown(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })
