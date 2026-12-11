import streamlit as st
from pipeline.indexer import index_repository
from services.answer_service import AnswerService

# Page Configuration
st.set_page_config(
    page_title="CodeInsight AI",
    page_icon="🔍",
    layout="wide"
)

# Session State Initialization
if "repo_slug" not in st.session_state:
    st.session_state.repo_slug = None

if "answer_service" not in st.session_state:
    st.session_state.answer_service = None

if "indexed" not in st.session_state:
    st.session_state.indexed = False

# Sidebar
with st.sidebar:
    st.title("🔍 CodeInsight AI")
    st.markdown(
        "### GitHub Repository Intelligence"
    )
    st.divider()
    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/psf/requests"
    )

    index_button = st.button(
        "📦 Index Repository",
        use_container_width=True
    )

    st.divider()

    if st.session_state.indexed:
        st.success(
            f"Repository: {st.session_state.repo_slug}"
        )

# Repository Indexing

if index_button:
    if not repo_url.strip():
        st.error(
            "Please enter a GitHub repository URL."
        )
    else:
        with st.spinner(
            "Indexing repository... This may take a while."
        ):
            try:
                result = index_repository(
                    repo_url.strip()
                )
                st.session_state.repo_slug = (
                    result.repo_name
                )
                st.session_state.indexed = True

                # Create the complete online pipeline
                st.session_state.answer_service = (
                    AnswerService(
                        result.repo_name
                    )
                )

                if result.already_indexed:
                    st.info(
                        f"Repository "
                        f"`{result.repo_name}` "
                        "is already indexed."
                    )
                else:
                    st.success(
                        "Repository indexed successfully!"
                    )
                    st.write(
                        f"**Python files:** "
                        f"{result.files}"
                    )
                    st.write(
                        f"**Chunks:** "
                        f"{result.chunks}"
                    )

            except Exception as e:
                st.session_state.indexed = False
                st.session_state.answer_service = None
                st.error(
                    f"Indexing failed: {e}"
                )

# Main Application
st.title("CodeInsight AI")
st.markdown(
    """
    Ask natural-language questions about a GitHub
    repository and get answers grounded in its source code.
    """
)

st.divider()

# Question Input
st.subheader("💬 Ask your repository")

question = st.text_area(
    "Question",
    placeholder=(
        "Example: How does the Session class "
        "handle HTTP requests?"
    ),
    height=100
)

ask_button = st.button(
    "🤖 Ask CodeInsight",
    type="primary",
    use_container_width=True
)

# Answer Generation
if ask_button:
    if not st.session_state.indexed:
        st.warning(
            "Please index a repository first."
        )
    elif not question.strip():
        st.warning(
            "Please enter a question."
        )
    else:
        with st.spinner(
            "Searching repository and generating answer..."
        ):
            try:
                response = (
                    st.session_state
                    .answer_service
                    .answer(
                        question.strip()
                    )
                )

                # Answer
                st.subheader("📝 Answer")
                st.markdown(
                    response.answer
                )
                st.divider()

                # Sources
                st.subheader("📚 Sources")
                if not response.sources:
                    st.info(
                        "No source chunks were returned."
                    )
                else:
                    for index, source in enumerate(
                        response.sources,
                        start=1
                    ):
                        function_name = (
                            source.function_name
                            if source.function_name
                            else "Module / Class"
                        )

                        with st.expander(
                            f"{index}. "
                            f"{source.file_path}"
                        ):

                            st.write(
                                f"**Function/Class:** "
                                f"`{function_name}`"
                            )

                            st.write(
                                f"**Lines:** "
                                f"{source.start_line}"
                                f"–"
                                f"{source.end_line}"
                            )

                            st.code(
                                source.code_text,
                                language="python"
                            )

            except Exception as e:
                st.error(
                    f"Failed to generate answer: {e}"
                )