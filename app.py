import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

CHROMA_DIR = "chroma_db"
TOP_K = 6
OLLAMA_MODEL = "llama3.2"

GREETINGS = {"hi", "hello", "hey", "hii", "hiya", "yo", "good morning", "good evening"}

MAX_HISTORY_TURNS = 3
# How many previous Q&A pairs to feed back to the LLM as context for
# follow-up questions (keeps the prompt from growing too large)


@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return vectorstore


@st.cache_resource
def load_llm():
    return ChatOllama(model=OLLAMA_MODEL)


def retrieve_chunks(vectorstore, query, k=TOP_K):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def format_chat_history(history):
    if not history:
        return ""

    recent = history[-MAX_HISTORY_TURNS:]
    formatted = "\n\n".join(
        f"Previous Question: {q}\nPrevious Answer: {a}"
        for q, a in recent
    )
    return f"Conversation so far:\n{formatted}\n\n"


def build_prompt(query, chunks, history):
    context = "\n\n".join(
        f"[Source: {c.metadata.get('source')}]\n{c.page_content}"
        for c in chunks
    )
    chat_history_block = format_chat_history(history)

    prompt = f"""{chat_history_block}Answer the question using ONLY the context below.
If the question refers to something from the conversation above (like "it" or "the second one"),
use the conversation history to understand what is being asked.
If the answer isn't in the context, say so clearly.

Context:
{context}

Question: {query}
"""
    return prompt


def generate_answer(llm, prompt):
    response = llm.invoke(prompt)
    return response.content


def is_greeting(query):
    return query.strip().lower() in GREETINGS


st.set_page_config(page_title="RAG Q&A Demo", page_icon="📄")
st.title("RAG Q&A Demo")
st.caption("Ask questions about your indexed research papers")

vectorstore = load_vectorstore()
llm = load_llm()

if "history" not in st.session_state:
    st.session_state.history = []
    # history stores (question, answer, sources) tuples now - sources
    # added so we can redisplay them each time the chat re-renders


# ---------------- SIDEBAR: conversation history list ----------------
with st.sidebar:
    # "with st.sidebar:" means everything indented under this block
    # gets drawn on the LEFT sidebar panel instead of the main page

    st.header("Conversation History")

    if not st.session_state.history:
        st.caption("No questions asked yet.")
        # Shows a placeholder message if nothing's been asked yet

    for i, (past_query, past_answer, _sources) in enumerate(reversed(st.session_state.history), 1):
        # reversed() puts the most recent question at the top of the list
        # "_sources" is unused here (underscore prefix is a Python convention
        # meaning "we're ignoring this value on purpose")
        with st.expander(f"{i}. {past_query}"):
            st.write(past_answer)


# ---------------- MAIN AREA: chat-style conversation ----------------
for past_query, past_answer, past_sources in st.session_state.history:
    # Replays every past exchange in order, top to bottom, so the full
    # conversation is visible as a chat thread every time the page reruns

    with st.chat_message("user"):
        # st.chat_message() draws a styled chat bubble - "user" gives it
        # a user-style avatar/alignment
        st.write(past_query)

    with st.chat_message("assistant"):
        # "assistant" gives it the AI-style avatar/alignment instead
        st.write(past_answer)

        if past_sources:
            with st.expander("Retrieved sources"):
                for c in past_sources:
                    st.markdown(f"**{c.metadata.get('source')}** (page {c.metadata.get('page')})")
                    st.text(c.page_content[:300] + "...")
                    st.divider()


query = st.chat_input("Ask a question...")
# st.chat_input() creates the chat-style input box. Unlike st.text_input,
# it's specifically designed to stay pinned at the bottom of the page and
# only returns a value the MOMENT the user submits a new message - the
# rest of the time it just sits there waiting, without re-running anything

if query:
    with st.chat_message("user"):
        st.write(query)
        # Immediately shows the new question in a chat bubble, before
        # the answer is even generated - so the user sees their message
        # appear right away, feels more responsive

    if is_greeting(query):
        answer = "Hello! Ask me a question about the indexed research papers."
        sources = []
        # No sources for greetings, since no retrieval happened

    else:
        with st.spinner("Retrieving relevant chunks..."):
            chunks = retrieve_chunks(vectorstore, query)

        with st.spinner("Generating answer..."):
            prompt = build_prompt(query, chunks, [(q, a) for q, a, _ in st.session_state.history])
            # Rebuilds a simple (question, answer) list from history
            # (dropping the sources) since format_chat_history() only
            # needs the question/answer text, not the source chunks
            answer = generate_answer(llm, prompt)

        sources = chunks

    with st.chat_message("assistant"):
        st.write(answer)
        if sources:
            with st.expander("Retrieved sources"):
                for c in sources:
                    st.markdown(f"**{c.metadata.get('source')}** (page {c.metadata.get('page')})")
                    st.text(c.page_content[:300] + "...")
                    st.divider()

    st.session_state.history.append((query, answer, sources))
    # Saves this exchange (including sources) to history, so it persists
    # and gets replayed correctly the next time the page reruns