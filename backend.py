
from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langgraph.types import interrupt,Command
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.tools import tool

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.graph.message import add_messages

import sqlite3
import requests
import math
import os


# ---------------- ENVIRONMENT ----------------

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")
hf_token = os.getenv("HF_TOKEN")


# ---------------- LLM MODEL ----------------

llmModel = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=512,
    max_retries=1,
    api_key=groq_api_key
)


# ---------------- HUGGINGFACE EMBEDDINGS ----------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={
        "device": "cpu",
        "token": hf_token
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)

# ---------------- RAG DOCUMENT INGESTION ----------------

def ingest_rag_document(file_path):

    DB_PATH = "faiss_db"

    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    if os.path.exists(DB_PATH):

        vector_store = FAISS.load_local(
            folder_path=DB_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        vector_store.add_documents(chunks)

    else:

        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

    vector_store.save_local(DB_PATH)

    return "Document successfully ingested"
# ---------------- RETRIEVER ----------------

def get_retriever():

    DB_PATH = "faiss_db"

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError("No PDF document has been uploaded yet.")

    vector_store = FAISS.load_local(
        folder_path=DB_PATH,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2}
    )

    return retriever


# ---------------- RAG TOOL ----------------

@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from uploaded PDF documents.
    Use this tool for factual or conceptual questions
    that may be answered using stored PDF documents.

    Args:
        query: The question that needs retrieval from PDF documents.
    """

    try:

        retriever = get_retriever()

        documents = retriever.invoke(query)

        if not documents:
            return "No relevant information found in the uploaded documents."

        formatted_documents = []

        for index, document in enumerate(documents, start=1):

            source = document.metadata.get("source", "unknown source")
            page = document.metadata.get("page", "unknown page")

            formatted_documents.append(
                f"Document {index}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {document.page_content}"
            )

        return "\n\n".join(formatted_documents)

    except FileNotFoundError:
        return "No PDF document has been uploaded yet."

    except Exception as e:
        return f"RAG retrieval error: {str(e)}"


# ---------------- TAVILY SEARCH TOOL ----------------

search_tool = TavilySearch(
    max_results=1,
    topic="general",
    search_depth="basic",
    tavily_api_key=tavily_api_key
)


# ---------------- SQLITE CONNECTION ----------------

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)


# ---------------- CALCULATOR TOOL ----------------

@tool
def calculator(expression: str) -> str:
    """
    Useful for simple mathematical calculations.

    Input should be a valid mathematical expression.
    Examples: 2+2, math.sqrt(16), 10*5
    """

    try:

        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed
        )

        return str(result)

    except Exception as e:

        return f"Calculation error: {str(e)}"


# ---------------- STOCK PRICE TOOL ----------------

@tool
def get_stock_price(symbol: str) -> str:
    """
    Gives the current stock price using Alpha Vantage API.
    """

    url = (
        f"https://www.alphavantage.co/query?"
        f"function=GLOBAL_QUOTE&symbol={symbol}"
        f"&apikey={os.getenv('ALPHAVANTAGE_API_KEY')}"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return str(response.json())

    except Exception as e:
        return f"Stock API error: {str(e)}"
    
#----------------Stock purchasing tool with HITL concept---------------
@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """

    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }

    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }    


# ---------------- TOOLS LIST ----------------

tools = [
    search_tool,
    get_stock_price,
    calculator,
    rag_tool,
    purchase_stock
]

llmModel = llmModel.bind_tools(tools)


# ---------------- CHAT STATE ----------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------- CHAT NODE ----------------

def chat_node(state: ChatState):
    """
    LLM node that can answer directly or call an appropriate tool.
    """

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"

           "- Whenever the user asks a question about an uploaded PDF, "
            "you MUST call rag_tool before answering.\n"

            "- Assume that the uploaded PDF is the context for questions "
            "about people, their skills, education, experience and projects.\n"

            "- Resolve pronouns like he, his, she and her using the "
            "uploaded PDF whenever possible.\n"

            "- Never ask the user to identify the person if the uploaded "
            "document contains the relevant information.\n"

            "- Use search_tool for current events, recent information, "
            "or information that requires an internet search.\n"

            "- Use calculator for mathematical calculations.\n"

            "- Use get_stock_price when the user asks for the current "
            "price of a stock.\n\n"

            "Answer general questions directly when no tool is required.\n"

            "Do not invent information from uploaded documents.\n"

            "If the user asks about a PDF but no document is available, "
            "ask them to upload a PDF.\n"

            "After receiving a tool result, provide a clear and helpful "
            "final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]

    response = llmModel.invoke(messages)
    print("\nAI CONTENT:", response.content)
    print("\nTOOL CALLS:", response.tool_calls)

    return {
        "messages": [response]
    }


# ---------------- TOOL NODE ----------------

tool_node = ToolNode(tools)


# ---------------- CHECKPOINT ----------------

checkpoint = SqliteSaver(conn)


# ---------------- GRAPH BUILDING ----------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge("tools", "chat_node")


# ---------------- COMPILE WORKFLOW ----------------

workflow = graph.compile(
    checkpointer=checkpoint
)


# ---------------- GET ALL THREADS ----------------

def get_all_threads():

    all_threads = set()

    for ckpt in checkpoint.list(None):

        all_threads.add(
            ckpt.config["configurable"]["thread_id"]
        )

    return list(all_threads)
