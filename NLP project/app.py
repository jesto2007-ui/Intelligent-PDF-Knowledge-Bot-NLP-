import streamlit as st
import os
from utils import process_pdf, get_chat_chain

st.set_page_config(page_title="DocuMind AI (Stable)", page_icon="📄")
st.header("📄 DocuMind AI: Legacy Mode")

if not os.getenv("GROQ_API_KEY"):
    st.error("❌ GROQ_API_KEY not found in .env file.")
    st.stop()

uploaded_file = st.file_uploader("Upload your document (PDF)", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    if "chat_chain" not in st.session_state:
        with st.spinner("Analyzing document..."):
            vector_db = process_pdf("temp.pdf")
            st.session_state.chat_chain = get_chat_chain(vector_db)
            st.session_state.chat_history = []

    user_query = st.chat_input("Ask a question about this PDF...")
    
    if user_query:
        # Standard input for ConversationalRetrievalChain
        response = st.session_state.chat_chain({
            "question": user_query, 
            "chat_history": st.session_state.chat_history
        })
        
        # In legacy mode, result is in the 'answer' key
        answer = response["answer"]
        st.session_state.chat_history.append((user_query, answer))
        
        for q, a in st.session_state.chat_history:
            st.chat_message("user").write(q)
            st.chat_message("assistant").write(a)