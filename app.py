import streamlit as st
import json
import os
import uuid
import hashlib

from model_loader import load_chatbot, get_reply, AVAILABLE_MODELS
from rag import build_knowledge_base, retrieve_relevant_chunks


# --------------------------------------------------
# 1. PAGE CONFIGURATION AND DESIGN
# --------------------------------------------------
st.set_page_config(
    page_title="My AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Overall page */
    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(59, 130, 246, 0.10), transparent 28%),
            var(--background-color);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 3rem;
        padding-bottom: 2rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.18);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    /* Main heading */
    .brand-row {
        display: flex;
        align-items: center;
        gap: 13px;
        margin-bottom: 10px;
        padding-top: 8px;
    }
    .brand-icon {
        width: 48px;
        height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 15px;
        color: white;
        font-size: 25px;
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.25);
    }
    .brand-title {
        font-size: 1.75rem;
        line-height: 1.4;
        font-weight: 750;
        letter-spacing: -0.7px;
    }
    .brand-subtitle {
        color: var(--text-color);
        opacity: 0.65;
        font-size: 0.92rem;
        margin-top: 4px;
    }

    /* Small information panels */
    .info-panel {
        padding: 15px 17px;
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 14px;
        background: rgba(128, 128, 128, 0.045);
        margin: 12px 0 18px 0;
    }
    .info-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.65;
        margin-bottom: 5px;
    }
    .info-value {
        font-size: 0.95rem;
        font-weight: 600;
    }

    /* Buttons and inputs */
    .stButton > button {
        border-radius: 10px;
        min-height: 2.55rem;
        font-weight: 600;
        transition: all 0.15s ease-in-out;
    }
    .stButton > button:hover {
        border-color: #3b82f6;
        color: #3b82f6;
    }
    [data-testid="stChatInput"] {
        border-radius: 16px;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(128, 128, 128, 0.12);
        border-radius: 16px;
        padding: 13px 16px;
        margin-bottom: 12px;
    }

    /* Sidebar headings */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        letter-spacing: -0.3px;
    }

    /* Hide Streamlit's default footer */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 2. CHAT HISTORY HELPERS
# --------------------------------------------------
CHAT_FILE = "chat_history.json"


def load_chats():
    if os.path.exists(CHAT_FILE):
        try:
            with open(CHAT_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_chats():
    with open(CHAT_FILE, "w", encoding="utf-8") as file:
        json.dump(st.session_state.chats, file, indent=4, ensure_ascii=False)


def create_new_chat():
    chat_id = str(uuid.uuid4())
    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm your AI assistant. You can ask me general questions "
                    "or upload a PDF/TXT document and ask questions about its contents."
                ),
            }
        ],
    }
    st.session_state.current_chat_id = chat_id
    save_chats()


def clear_uploaded_documents():
    """Clear the uploader and its indexed knowledge base before the next rerun."""
    for key in (
        "document_uploader",
        "knowledge_base",
        "document_names",
        "file_signature",
        "rag_error",
        "chunk_count",
    ):
        st.session_state.pop(key, None)


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None


# --------------------------------------------------
# 3. SIDEBAR: MODEL, DOCUMENTS, HISTORY, SETTINGS
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🤖 My AI")
    st.caption("Your personal document-aware assistant")
    st.divider()

    st.markdown("### 🧠 Language model")
    selected_model_name = st.selectbox(
        "Choose a model",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        help="Models run locally on the computer. The selected model is downloaded when needed.",
    )
    model_id = AVAILABLE_MODELS[selected_model_name]

    st.divider()
    st.markdown("### 📚 Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="document_uploader",
        help="Upload one or more PDF or TXT files. The chatbot will search them when you ask a question.",
    )

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} document(s) selected")
        for uploaded_file in uploaded_files:
            st.caption(f"📄 {uploaded_file.name}")

    if st.button(
        "Remove uploaded documents",
        use_container_width=True,
        on_click=clear_uploaded_documents,
    ):
        pass

    st.divider()
    st.markdown("### 💬 Conversations")

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        create_new_chat()
        st.rerun()

    chat_ids = list(st.session_state.chats.keys())[::-1]

    if not chat_ids:
        st.caption("Your conversations will appear here.")
    else:
        for chat_id in chat_ids:
            chat = st.session_state.chats[chat_id]
            title = chat.get("title", "Untitled chat")
            short_title = title if len(title) <= 27 else title[:24] + "..."

            col_chat, col_delete = st.columns([5, 1])
            with col_chat:
                is_current = st.session_state.current_chat_id == chat_id
                button_label = f"{'● ' if is_current else '　'}{short_title}"
                if st.button(
                    button_label,
                    key=f"open_{chat_id}",
                    use_container_width=True,
                ):
                    st.session_state.current_chat_id = chat_id
                    st.rerun()

            with col_delete:
                if st.button("✕", key=f"delete_{chat_id}", help="Delete this chat"):
                    del st.session_state.chats[chat_id]
                    if st.session_state.current_chat_id == chat_id:
                        st.session_state.current_chat_id = None
                    save_chats()
                    st.rerun()

    if st.session_state.chats:
        if st.button("Clear all conversations", use_container_width=True):
            st.session_state.chats = {}
            st.session_state.current_chat_id = None
            save_chats()
            st.rerun()

    st.divider()
    st.markdown("### ⚙️ Response settings")
    temperature = st.slider(
        "Creativity",
        min_value=0.1,
        max_value=1.2,
        value=0.7,
        step=0.1,
        help="Lower values make responses more focused. Higher values allow more creativity.",
    )
    max_new_tokens = st.slider(
        "Maximum answer length",
        min_value=32,
        max_value=1024,
        value=512,
        step=64,
        help="Controls the maximum number of new tokens generated.",
    )

    st.caption("Tip: Use a lower creativity setting for document-based questions")


# --------------------------------------------------
# 4. BUILD / UPDATE THE KNOWLEDGE BASE
# --------------------------------------------------
if uploaded_files:
    current_file_signature = tuple(
        (file.name, hashlib.sha256(file.getvalue()).hexdigest())
        for file in uploaded_files
    )

    if st.session_state.get("file_signature") != current_file_signature:
        with st.spinner("Reading documents and creating semantic embeddings..."):
            knowledge_base, chunk_count, error_message = build_knowledge_base(uploaded_files)
            st.session_state.knowledge_base = knowledge_base
            st.session_state.document_names = [file.name for file in uploaded_files]
            st.session_state.file_signature = current_file_signature
            st.session_state.rag_error = error_message
            st.session_state.chunk_count = chunk_count


# --------------------------------------------------
# 5. LOAD THE SELECTED LANGUAGE MODEL
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading language model...")
def get_model(selected_model_id):
    return load_chatbot(selected_model_id)


try:
    tokenizer, model, device = get_model(model_id)
    model_status = f"Running on {device.upper()}"
except Exception as error:
    st.error("The AI model could not be loaded.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# 6. ENSURE A CHAT IS OPEN
# --------------------------------------------------
if (
    st.session_state.current_chat_id is None
    or st.session_state.current_chat_id not in st.session_state.chats
):
    create_new_chat()

current_chat = st.session_state.chats[st.session_state.current_chat_id]
messages = current_chat["messages"]


# --------------------------------------------------
# 7. MAIN CHAT HEADER
# --------------------------------------------------
st.markdown(
    """
    <div class="brand-row">
        <div class="brand-icon">✦</div>
        <div>
            <div class="brand-title">My AI Assistant</div>
            <div class="brand-subtitle">Ask questions, explore ideas, and chat with your documents.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

status_col1, status_col2, status_col3 = st.columns([1, 1, 2])
with status_col1:
    st.markdown(
        f'<div class="info-panel"><div class="info-label">Selected model</div>'
        f'<div class="info-value">{selected_model_name}</div></div>',
        unsafe_allow_html=True,
    )
with status_col2:
    st.markdown(
        f'<div class="info-panel"><div class="info-label">Device</div>'
        f'<div class="info-value">{model_status}</div></div>',
        unsafe_allow_html=True,
    )
with status_col3:
    if st.session_state.get("rag_error"):
        st.error(st.session_state.rag_error)
    elif st.session_state.get("knowledge_base"):
        file_count = len(st.session_state.get("document_names", []))
        chunk_count = st.session_state.get("chunk_count", 0)
        st.markdown(
            f'<div class="info-panel"><div class="info-label">Knowledge base</div>'
            f'<div class="info-value">✓ {file_count} file(s) indexed · {chunk_count} text chunk(s)</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="info-panel"><div class="info-label">Knowledge base</div>'
            '<div class="info-value">No documents uploaded · General chat mode</div></div>',
            unsafe_allow_html=True,
        )

st.markdown(f"#### {current_chat.get('title', 'New Chat')}")


# --------------------------------------------------
# 8. WELCOME PANEL FOR A NEW CONVERSATION
# --------------------------------------------------
if len(messages) == 1 and messages[0]["role"] == "assistant":
    st.markdown(
        """
        <div class="info-panel">
            <div style="font-size:1.2rem;font-weight:700;margin-bottom:6px;">
                What would you like to work on?
            </div>
            <div style="opacity:0.72;">
                Ask a question below, or upload a PDF/TXT file from the sidebar
                to retrieve answers from your own documents.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    prompt_cols = st.columns(3)
 

# --------------------------------------------------
# 9. DISPLAY CHAT HISTORY
# --------------------------------------------------
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 10. USER INPUT, RETRIEVAL, AND AI RESPONSE
# --------------------------------------------------
user_text = st.chat_input("Enter your message here..")

if not user_text and st.session_state.get("pending_prompt"):
    user_text = st.session_state.pop("pending_prompt")

if user_text:
    messages.append({"role": "user", "content": user_text})

    if current_chat["title"] == "New Chat":
        current_chat["title"] = user_text[:35]
        if len(user_text) > 35:
            current_chat["title"] += "..."

    save_chats()

    with st.chat_message("user"):
        st.markdown(user_text)

    # with st.chat_message("assistant"):
    #     with st.spinner("Searching your documents and preparing an answer..."):
    #         try:
    #             context = ""
    #             knowledge_base = st.session_state.get("knowledge_base")

    #             if knowledge_base:
    #                 retrieved_chunks = retrieve_relevant_chunks(
    #                     user_text,
    #                     knowledge_base,
    #                     top_k=3,
    #                 )
    with st.chat_message("assistant"):

        knowledge_base=st.session_state.get("knowledge_base")

        if knowledge_base:
            spinner_text = "Searching your documents and preparing an answer..."
        else:
            spinner_text = "Preparing your answer..."

        with st.spinner(spinner_text):
            try:
                context=""
                
                if knowledge_base:
                    retrieved_chunks=retrieve_relevant_chunks(
                        user_text,
                        knowledge_base,
                        top_k=3,
                    )
                        
                
                    if retrieved_chunks:
                        context = "\n\n".join(
                            f"Source: {item['source']}\n{item['text']}"
                            for item in retrieved_chunks
                        )

                        with st.expander("📖 View retrieved document passages"):
                            for item in retrieved_chunks:
                                st.markdown(f"**Source:** {item['source']}")
                                st.write(item["text"])
                                st.caption(
                                    f"Similarity score: {item.get('score', 0.0):.3f}"
                                )
                    else:
                        context = (
                            "No relevant text was found in the uploaded documents."
                        )

                answer = get_reply(
                    user_text=user_text,
                    messages=messages[:-1],
                    tokenizer=tokenizer,
                    model=model,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    context=context,
                )
                st.markdown(answer)

            except Exception as error:
                answer = "Sorry, I ran into a problem while creating a reply."
                st.error(answer)
                st.exception(error)

    messages.append({"role": "assistant", "content": answer})
    save_chats()

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------
st.markdown(
    """
    <div style="
        text-align: center;
        color: gray;
        font-size: 13px;
        padding: 20px 0 10px 0;
    ">
        Developed by <strong>Nikesh Shrestha</strong>
    </div>
    """,
    unsafe_allow_html=True
)
