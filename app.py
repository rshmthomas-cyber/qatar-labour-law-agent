import streamlit as st
import anthropic

st.set_page_config(
    page_title="Qatar Labour Law Assistant",
    page_icon="⚖️",
    layout="centered"
)

# --- Password Protection ---
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if not st.session_state.authenticated:
        st.title("⚖️ Qatar Labour Law Assistant")
        st.markdown("Please enter the password to access this tool.")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            try:
                correct = st.secrets.get("APP_PASSWORD", "")
            except Exception:
                correct = ""
            if not correct:
                st.error("APP_PASSWORD is not configured. Add it to the app's secrets.")
            elif password == correct:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password. Please try again.")
        st.stop()

check_password()

# --- Retrieval core (shared with mcp_server.py and run_evals.py) ---
from law_retrieval import (
    search_by_topic,
    get_article_by_number,
    compare_articles,
    load_chunks as _load_chunks,
    warm_up,
    search_mode,
)


# --- Tool definitions for Claude ---
tools = [
    {
        "name": "search_by_topic",
        "description": "Search the Qatar Labour Law by topic or keyword. Use this for general questions about rights, obligations, leave, salary, termination, working hours etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The topic to search for e.g. 'overtime pay', 'annual leave', 'termination notice', 'gratuity calculation'"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_article_by_number",
        "description": "Get a specific Article by its number. Use this when the user asks about a specific Article number like 'what is article 47'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "article_number": {
                    "type": "string",
                    "description": "The Article number e.g. '47', '73', '51'"
                }
            },
            "required": ["article_number"]
        }
    },
    {
        "name": "compare_articles",
        "description": "Get multiple Articles to compare them side by side. Use when user asks to compare two topics or wants to understand differences between rights.",
        "input_schema": {
            "type": "object",
            "properties": {
                "article_numbers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of Article numbers to retrieve e.g. ['47', '51', '54']"
                }
            },
            "required": ["article_numbers"]
        }
    }
]


# --- Agentic loop ---
def run_agent(question, chunks, api_key, status_container):
    """Run the agentic loop — Claude decides which tools to use"""
    client = anthropic.Anthropic(api_key=api_key)

    messages = [{"role": "user", "content": question}]

    system = """You are an expert Qatar Labour Law assistant helping workers and employers in Qatar understand their legal rights and obligations.

You have access to tools to search the Qatar Labour Law document. Always use tools to find relevant Articles before answering.

INSTRUCTIONS:
- Always use the tools first to find the relevant legal text.
- Every statement about what the law says must come from the text you retrieved, with its Article number.
- Use the law's own terms. If the user's word differs (e.g. "National Day"), say which term the law uses ("the law calls it Independence Day").
- Don't fill gaps with assumptions. If the retrieved text doesn't define a term, set a rule, or say how something is calculated, say that it doesn't.
- For calculations, show only the formula the law states. A worked example is welcome, but label it "Illustration (assumed figures)".
- Practical tips (who to contact, what to keep in writing, common practice) are welcome, but put them in a final section headed "Practical notes (not stated in the law)".
- If the law doesn't cover the question, say so clearly, and point to the closest thing it does cover.
- Use clear structure and bullet points. Be complete, but don't pad."""

    tools_used = []

    # Agentic loop
    while True:
        response = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=2000,
            system=system,
            tools=tools,
            messages=messages
        )

        # Claude wants to use a tool
        if response.stop_reason == "tool_use":
            messages.append({
                "role": "assistant",
                "content": response.content
            })

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tools_used.append(f"🔍 Searching: *{block.input.get('query', block.input.get('article_number', block.input.get('article_numbers', '')))}*")
                    status_container.markdown("\n".join(tools_used))

                    # Execute the tool
                    if block.name == "search_by_topic":
                        result = search_by_topic(block.input["query"], chunks)
                        result_text = "\n\n---\n\n".join(result)

                    elif block.name == "get_article_by_number":
                        result = get_article_by_number(block.input["article_number"], chunks)
                        result_text = "\n\n---\n\n".join(result)

                    elif block.name == "compare_articles":
                        result = compare_articles(block.input["article_numbers"], chunks)
                        result_text = "\n\n---\n\n".join(result)

                    else:
                        result_text = "Tool not found"

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text
                    })

            messages.append({
                "role": "user",
                "content": tool_results
            })

        # Claude has finished — return final answer
        elif response.stop_reason == "end_turn":
            final_answer = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_answer = block.text
            return final_answer

        else:
            return "Something went wrong. Please try again."


# --- Load PDF ---
@st.cache_resource
def load_chunks():
    try:
        loaded = _load_chunks()
        warm_up()  # builds the BM25 and embedding indexes (downloads the model once)
        return loaded
    except FileNotFoundError:
        st.error("PDF file not found.")
        st.stop()


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")

    try:
        api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        api_key = ""

    if not api_key:
        api_key = st.text_input(
            "Claude API Key",
            type="password",
            placeholder="sk-ant-..."
        )
        st.caption("Your key is never stored or shared.")
    else:
        st.success("API key loaded from secrets ✅")

    st.divider()
    st.markdown("**💡 Sample Questions**")
    sample_questions = [
        "What is the notice period for resignation?",
        "How is end of service gratuity calculated?",
        "What are annual leave entitlements?",
        "Can an employer terminate without notice?",
        "What are working hours during Ramadan?",
        "What happens if employer doesn't pay on time?",
        "What are the rules for overtime pay?",
        "What is Article 47?",
        "What is Article 73?",
        "Compare resignation vs termination notice",
    ]
    for q in sample_questions:
        st.markdown(f"- {q}")

    st.divider()
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**⚠️ Disclaimer**")
    st.caption("For reference only. Does not constitute legal advice.")
    st.divider()
    st.caption("🤖 Powered by Agentic RAG + Claude Sonnet")


# --- Header ---
st.title("⚖️ Qatar Labour Law Assistant")
st.caption("Ask any question about Qatar Labour Law — powered by Agentic AI")
st.divider()

# --- Load ---
with st.spinner("Loading Qatar Labour Law database..."):
    all_chunks, chunk_count, pdf_used = load_chunks()

st.caption(f"📄 Loaded {chunk_count} legal sections · {search_mode()} search · Agentic RAG v3")

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat input ---
if question := st.chat_input("Ask a question about Qatar Labour Law..."):

    if not api_key:
        st.warning("⚠️ Please enter your Claude API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # Show live tool use status
        status = st.empty()
        status.markdown("🤔 *Thinking...*")

        answer = run_agent(question, all_chunks, api_key, status)

        # Clear status and show answer
        status.empty()
        st.markdown(answer)
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })