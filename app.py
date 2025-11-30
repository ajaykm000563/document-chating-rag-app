import streamlit as st
import tempfile
from DocumentRag import vector_store_rag, Use_Rag_System  # import your RAG functions

st.set_page_config(page_title="PDF Chat UI", page_icon="📄")

# ---------- Session State ----------
if "chat_started" not in st.session_state:
    st.session_state.chat_started = False

if "pdf_file_name" not in st.session_state:
    st.session_state.pdf_file_name = None

if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

st.title("📄 Chat with PDF")

# ----------------- STEP 1: Upload + Start Chat -----------------
if not st.session_state.chat_started:
    uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])

    if uploaded_file is not None:
        st.session_state.pdf_file_name = uploaded_file.name

        # Save uploaded file to a temporary path
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name

        st.session_state.pdf_path = temp_path
        st.success(f"Uploaded: {uploaded_file.name}")

    start_disabled = (
        st.session_state.pdf_file_name is None
        or st.session_state.pdf_path is None
    )

    if st.button("🚀 Start Chat", disabled=start_disabled):
        # Build vector store from the uploaded PDF
        with st.spinner("Building vector store from your PDF..."):
            st.session_state.vector_store = vector_store_rag(
                st.session_state.pdf_path
            )
        st.session_state.chat_started = True
        st.rerun()  # Hide upload and button

# ----------------- STEP 2: Chat UI -----------------
else:
    st.subheader("💬 Ask questions about your PDF")

    # Show which PDF is in use
    if st.session_state.pdf_file_name:
        st.caption(f"Using PDF: **{st.session_state.pdf_file_name}**")

    user_question = st.text_input("Your question:")

    # ---------- Buttons in the same row ----------
    col1, col2 = st.columns([1, 1])

    with col1:
        send_clicked = st.button("Send Question")

    with col2:
        reset_clicked = st.button("🔁 Upload another PDF")

    # Button Logic
    if send_clicked:
        if not user_question.strip():
            st.warning("Please type a question first.")
        elif st.session_state.vector_store is None:
            st.error("Vector store not initialized. Please restart and upload a PDF.")
        else:
            with st.spinner("Thinking..."):
                answer = Use_Rag_System(st.session_state.vector_store, user_question)

            st.write("🧠 **Model answer:**")
            st.write(answer)

    if reset_clicked:
        st.session_state.chat_started = False
        st.session_state.pdf_file_name = None
        st.session_state.pdf_path = None
        st.session_state.vector_store = None
        st.rerun()
