import streamlit as st
import os
import time
import json
from dotenv import load_dotenv

# LangChain components
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools.retriever import create_retriever_tool

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Research Assistant 📚",
    page_icon="🔬",
    layout="wide"
)

# --- ENVIRONMENT VARIABLES & API KEYS ---
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- MOCK AUTHENTICATION (Replace with a robust solution like streamlit-authenticator in production) ---
# For demonstration, we'll use a simple password-based login.
def check_password():
    """Returns `True` if the user had the correct password."""
    if "password_correct" not in st.session_state:
        # First run, show input for password.
        st.header("Login to Research Assistant")
        password = st.text_input("Enter Password", type="password")
        if st.button("Login"):
            if password == "research":  # Simple hardcoded password
                st.session_state["password_correct"] = True
                st.session_state["username"] = "researcher" # Mock username
                st.rerun()
            else:
                st.error("The password you entered is incorrect.")
        return False
    elif not st.session_state["password_correct"]:
        # Password not correct, show input again.
        st.header("Login to Research Assistant")
        password = st.text_input("Enter Password", type="password")
        if st.button("Login"):
            if password == "research":
                st.session_state["password_correct"] = True
                st.session_state["username"] = "researcher"
                st.rerun()
            else:
                st.error("The password you entered is incorrect.")
        return False
    else:
        # Password correct.
        return True

if not check_password():
    st.stop()  # Do not render the rest of the app if the user is not logged in.

# --- AGENT AND TOOLS SETUP ---
# This setup is done once and cached for efficiency.
@st.cache_resource
def get_agent_executor():
    # LLM
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3, google_api_key=GOOGLE_API_KEY)
    
    # Web Search Tool
    search_tool = TavilySearchResults(k=5, tavily_api_key=TAVILY_API_KEY)
    search_tool.name = "web_search"
    search_tool.description = "A search engine optimized for comprehensive, accurate, and trusted results. Use this for general web searches."
    
    return llm, [search_tool]

llm, base_tools = get_agent_executor()

# --- HELPER FUNCTIONS ---
def get_retriever_from_file(uploaded_file):
    """Creates a retriever from an uploaded file."""
    if uploaded_file:
        try:
            # Save temp file
            with open(uploaded_file.name, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Loader
            loader = PyPDFLoader(uploaded_file.name)
            documents = loader.load()

            # Splitter
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            docs = text_splitter.split_documents(documents)

            # Embeddings & Vector Store
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)
            vector_store = FAISS.from_documents(docs, embeddings)

            # Clean up temp file
            os.remove(uploaded_file.name)

            return vector_store.as_retriever(search_kwargs={"k": 3})
        except Exception as e:
            st.error(f"Error processing file: {e}")
            return None
    return None

def initialize_user_session():
    """Initializes session state for a user."""
    username = st.session_state.get("username", "default_user")
    if "user_data" not in st.session_state:
        st.session_state.user_data = {}
    
    if username not in st.session_state.user_data:
        st.session_state.user_data[username] = {
            "history": {}, # chat_id -> {messages, sources, file_name}
            "current_chat_id": None
        }

def start_new_chat():
    """Starts a new chat session."""
    username = st.session_state.username
    chat_id = f"chat_{int(time.time())}"
    st.session_state.user_data[username]["history"][chat_id] = {
        "messages": [],
        "sources": [],
        "file_name": None
    }
    st.session_state.user_data[username]["current_chat_id"] = chat_id
    st.session_state.messages = []
    st.session_state.sources = []
    st.session_state.uploaded_file_name = None
    st.session_state.retriever_tool = None

# --- UI RENDERING ---
initialize_user_session()
username = st.session_state.username
user_data = st.session_state.user_data[username]

# Sidebar for history and controls
with st.sidebar:
    st.title(f"Welcome, {username.capitalize()}!")
    
    if st.button("Logout", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.header("Controls")
    if st.button("➕ New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    uploaded_file = st.file_uploader(
        "Upload a document (PDF)",
        type=['pdf'],
        help="Upload a document to chat with it and ground the research."
    )
    
    st.header("Chat History")
    if not user_data["history"]:
        st.write("No chats yet.")
    else:
        # Display chats in descending order (newest first)
        for chat_id in sorted(user_data["history"].keys(), reverse=True):
            chat_title = chat_id
            if user_data["history"][chat_id]["messages"]:
                 # Use the first user message as title
                first_message = user_data["history"][chat_id]["messages"][0]['content']
                chat_title = f"{first_message[:30]}..."
            
            if st.button(chat_title, key=chat_id, use_container_width=True):
                user_data["current_chat_id"] = chat_id
                # Load chat data into session state
                st.session_state.messages = [HumanMessage(**msg) if msg['type'] == 'human' else AIMessage(**msg) for msg in user_data["history"][chat_id]["messages"]]
                st.session_state.sources = user_data["history"][chat_id]["sources"]
                st.session_state.uploaded_file_name = user_data["history"][chat_id]["file_name"]
                st.session_state.retriever_tool = None # Reset retriever tool
                st.rerun()

# Ensure a chat is selected
if not user_data["current_chat_id"]:
    start_new_chat()

current_chat_id = user_data["current_chat_id"]

# --- MAIN CHAT INTERFACE ---
st.title("🔬 Research Assistant")
st.write("Powered by Gemini and LangChain's ReAct Agent Framework.")

# Display current uploaded file info
if st.session_state.get("uploaded_file_name"):
    st.info(f"Context: `{st.session_state.uploaded_file_name}` is uploaded for this chat.")

# Handle file upload logic
if uploaded_file and not st.session_state.get("uploaded_file_name"):
    with st.spinner("Processing document..."):
        retriever = get_retriever_from_file(uploaded_file)
        if retriever:
            st.session_state.retriever_tool = create_retriever_tool(
                retriever,
                "document_retriever",
                "Searches and returns relevant information from the uploaded user document."
            )
            st.session_state.uploaded_file_name = uploaded_file.name
            user_data["history"][current_chat_id]["file_name"] = uploaded_file.name
            st.success("Document processed! You can now ask questions about it.")
            st.rerun()

# Display chat messages from history
for message in st.session_state.get("messages", []):
    with st.chat_message(message.type):
        st.markdown(message.content)

# Chat input
if prompt := st.chat_input("Ask a research question..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("human"):
        st.markdown(prompt)

    with st.chat_message("ai"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Add retriever tool if it exists for this session
        final_tools = base_tools
        if st.session_state.get("retriever_tool"):
            final_tools = base_tools + [st.session_state.retriever_tool]

        # ReAct Agent Prompt
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful research assistant. Answer the user's questions as detailed as possible based on the provided context and your knowledge. Search the web if you need more information. Yor response shoulde be descriptive and must contain atleast 1000 words in the answer. Always cite your sources clearly at the end of your response."),
            ("user", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        agent = create_tool_calling_agent(llm, final_tools, prompt_template)
        agent_executor = AgentExecutor(agent=agent, tools=final_tools, verbose=True)

        chat_history_for_agent = st.session_state.get("messages", [])[:-1] # Exclude the current prompt

        with st.spinner("Thinking & Researching..."):
            response = agent_executor.invoke({
                "input": prompt,
                "chat_history": chat_history_for_agent
            })

        output = response.get("output", "I couldn't find an answer.")
        st.markdown(output)

        # Update message history
        st.session_state.messages.append(AIMessage(content=output))
        
        # Save chat to user data
        serializable_messages = []
        for msg in st.session_state.messages:
            serializable_messages.append({"type": msg.type, "content": msg.content})
        
        user_data["history"][current_chat_id]["messages"] = serializable_messages
        # Note: Extracting and saving sources from the agent's intermediate steps would be more complex.
        # For simplicity, this example just saves the final conversation.
        # The agent is designed to include sources in its final output string.