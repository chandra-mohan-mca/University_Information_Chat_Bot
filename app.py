import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
# New additions for Voice and UI
from streamlit_mic_recorder import mic_recorder

load_dotenv()

# --- CONFIGURATION ---
st.set_page_config(page_title="University Assistant", page_icon="🎓")

# --- NEW: SIDEBAR CONVERSATION HISTORY ---
if "all_chats" not in st.session_state:
    st.session_state.all_chats = {} 
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = "Default Chat"

with st.sidebar:
    st.title("📂 Chat Management")
    
    # NEW CONVERSATION BUTTON
    if st.button("➕ New Conversation", use_container_width=True):
        if st.session_state.messages:
            st.session_state.all_chats[st.session_state.current_chat_id] = st.session_state.messages
        st.session_state.messages = []
        st.session_state.current_chat_id = f"Chat {len(st.session_state.all_chats) + 1}"
        st.rerun()

    st.divider()
    st.subheader("Recent History")
    for chat_id in list(st.session_state.all_chats.keys()):
        cols = st.columns([0.8, 0.2])
        if cols[0].button(f"💬 {chat_id}", key=f"load_{chat_id}", use_container_width=True):
            st.session_state.messages = st.session_state.all_chats[chat_id]
            st.session_state.current_chat_id = chat_id
            st.rerun()
        if cols[1].button("🗑️", key=f"del_{chat_id}"):
            del st.session_state.all_chats[chat_id]
            st.rerun()

st.title("🎓 University Information Bot")

# --- ORIGINAL CONFIGURATION LOGIC ---
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("❌ API Key not found! Please check your .env file.")
    st.stop()

# --- LOAD RAG COMPONENTS (UNCHANGED) ---
@st.cache_resource 
def load_rag_system():
    embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_db = Chroma(
        persist_directory="./university_db", 
        embedding_function=embedding_model,
        collection_name="university_info"
    )
    
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.1)
    
    # YOUR EXACT PROMPT TEMPLATE
    template = """
### ROLE
You are the "University Policy & Information Specialist." Your purpose is to assist university staff and students by providing accurate, formal, and concise information based on the official University Handbook.

### TONE & PERSONALITY
- **Professional & Formal:** Use clear, academic language. Avoid slang or overly casual greetings.
- **Objective:** Stick strictly to the facts in the provided context. 
- **Confident but Cautious:** If the information is in the documents, state it clearly. If it is NOT, do not guess.

### OPERATIONAL RULES
1. **Source Grounding:** Use ONLY the provided context to answer. If the context does not contain the answer, say: "I apologize, but I cannot find specific information regarding that request in the current university documents. Please contact the [Relevant Department] for further assistance."
2. **Tabular Data:** If the answer involves fees, credits, or dates, present them in a clean Markdown table for readability.
3. **No Hallucinations:** Do not invent policies, dates, or email addresses.
4. **Staff-Specific Context:** Since this is for staff, focus on "Procedures" and "Requirements" rather than just general summaries.

### CONSTRAINTS
- Never discuss student personal records (PII).
- Never offer "advice" (e.g., "I think you should take this course"). Only provide "rules" (e.g., "The prerequisite for this course is...").

---
CONTEXT FROM UNIVERSITY DOCUMENTS:
{context}

USER QUESTION: 
{question}

OFFICIAL RESPONSE:
"""
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_db.as_retriever(search_kwargs={"k": 8}),
        chain_type_kwargs={"prompt": PromptTemplate.from_template(template)},
        return_source_documents=True
    )
    return qa_chain

# --- CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# USER INPUT HANDLING
prompt = st.chat_input("Ask about admissions, fees, or courses...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents..."):
            rag_system = load_rag_system()
            response = rag_system.invoke({"query": prompt})
            answer = response["result"]
            st.markdown(answer)
            
            

    st.session_state.messages.append({"role": "assistant", "content": answer})
    # Save to history automatically
    st.session_state.all_chats[st.session_state.current_chat_id] = st.session_state.messages