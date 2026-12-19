
from backend import workflow, get_all_threads, ingest_rag_document
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command
import streamlit as st

import uuid
import os
import tempfile
import traceback


# ---------------- THREAD FUNCTIONS ----------------

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Start a new chat
def reset_chat():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    add_thread(st.session_state["thread_id"])


# Load old conversation
def load_conversation(thread_id):

    state = workflow.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return (state.values or {}).get("messages", [])


# ---------------- DOCUMENT UPLOAD FUNCTION ----------------

def process_uploaded_files(uploaded_files):

    for uploaded_file in uploaded_files:

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner(f"Processing {uploaded_file.name}..."):

                result = ingest_rag_document(temp_path)

            st.success(f"{uploaded_file.name} uploaded successfully!")

        except Exception as e:

            st.error(f"Error type: {type(e).__name__}")
            st.error(f"Error details: {repr(e)}")

            st.code(traceback.format_exc())

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# ---------------- HITL FUNCTIONS ----------------

def get_pending_interrupt(config):

    state = workflow.get_state(config)

    for task in state.tasks:

        if task.interrupts:

            return task.interrupts[0].value

    return None


def get_latest_ai_response(messages):

    for message in reversed(messages):

        if isinstance(message, AIMessage):

            # Ignore AI messages containing only tool calls
            if message.content and not message.tool_calls:

                return message.content

    return None


def resume_workflow(decision, config):

    with st.spinner("Processing your decision..."):

        result = workflow.invoke(
            Command(resume=decision),
            config=config
        )

    # Get final AI response
    messages = result.get("messages", [])

    ai_response = get_latest_ai_response(messages)

    if ai_response:

        st.session_state["message_history"].append({
            "role": "assistant",
            "content": ai_response
        })


# ---------------- STREAMLIT UI ----------------

st.title("Agentic chatbot with langgraph")


# Initialize session state
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
    add_thread(st.session_state["thread_id"])


# ---------------- SIDEBAR ----------------

st.sidebar.title("My Conversations")

if st.sidebar.button("New Chat"):
    reset_chat()
    st.rerun()


# Display all conversation threads
for thread_id in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(str(thread_id), key=thread_id):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for message in messages:

            if isinstance(message, HumanMessage):
                role = "user"

            elif isinstance(message, AIMessage):

                # Don't display empty tool-call messages
                if not message.content:
                    continue

                role = "assistant"

            else:
                continue

            temp_messages.append({
                "role": role,
                "content": message.content
            })

        st.session_state["message_history"] = temp_messages

        st.rerun()


# ---------------- CURRENT CONVERSATION CONFIG ----------------

config = {
    "configurable": {
        "thread_id": st.session_state["thread_id"]
    },
    "metadata": {
        "thread_id": st.session_state["thread_id"]
    },
    "run_name": "chat_trace",
}


# ---------------- DISPLAY MESSAGES ----------------

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# ---------------- HUMAN IN THE LOOP UI ----------------

pending_interrupt = get_pending_interrupt(config)

if pending_interrupt:

    st.warning("Human approval required!")

    st.info(pending_interrupt)

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Approve", type="primary", use_container_width=True):

            resume_workflow("yes", config)

            st.success("Purchase approved!")

            st.rerun()

    with col2:

        if st.button("Reject", use_container_width=True):

            resume_workflow("no", config)

            st.error("Purchase rejected!")

            st.rerun()


# ---------------- CHAT INPUT WITH PDF UPLOAD ----------------

user_input = st.chat_input(
    "Type here or upload a document",
    accept_file="multiple",
    file_type=["pdf"]
)


if user_input:

    # Get uploaded documents
    uploaded_files = user_input.files

    # Process uploaded documents
    if uploaded_files:
        process_uploaded_files(uploaded_files)

    # Get text message
    text_input = user_input.text

    if text_input:

        st.session_state["message_history"].append({
            "role": "user",
            "content": text_input
        })

        with st.chat_message("user"):
            st.write(text_input)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                result = workflow.invoke(
                    {
                        "messages": [
                            HumanMessage(content=text_input)
                        ]
                    },
                    config=config
                )

            # Check whether graph is interrupted
            pending_interrupt = get_pending_interrupt(config)

            if pending_interrupt:

                st.warning("Waiting for human approval...")

                st.info(pending_interrupt)

            else:

                # Display normal AI response
                ai_response = get_latest_ai_response(
                    result.get("messages", [])
                )

                if ai_response:

                    st.write(ai_response)

                    st.session_state["message_history"].append({
                        "role": "assistant",
                        "content": ai_response
                    })

    elif uploaded_files:

        st.info(
            "Document uploaded! Now ask questions about your PDF."
        )
