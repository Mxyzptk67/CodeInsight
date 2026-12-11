import streamlit as st
from services.answer_service import AnswerService
from pipeline.indexer import index_repository
from shared.config import repo_slug

st.set_page_config(
    page_title="CodeInsight AI",
    page_icon="🤖",
    layout="wide"
)

repo_url = st.text_input(
    "GitHub Repository URL"
)

if st.button("Load Repository"):
    question = st.text_input("Ask a question")

if st.button("Ask"):
    response = (st.session_state.answer_service.answer(question))
    st.markdown(response.answer)
    

