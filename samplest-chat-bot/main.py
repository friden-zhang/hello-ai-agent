import os
import uuid
from typing import Annotated
from typing_extensions import TypedDict
from loguru import logger
from dotenv import load_dotenv

# LangGraph imports would go here
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# Langchain and OpenAI imports would go here
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


# Load environment variables from .env file
load_dotenv()

# Define the structure of the chat state
class ChatState(TypedDict):
    # TODO: Annotated means ?
    messages: Annotated[list[BaseMessage], add_messages] # use add_messages to append messages, not overwrite

# Define a LLM chat model
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
llm = ChatOpenAI(model=LLM_MODEL, temperature=0.3)

def llm_node(state: ChatState) -> dict:
    """Function to interact with the LLM chat model."""
    messages = state["messages"]
    ai_message = llm.invoke(messages)
    return {"messages": [ai_message]}

if __name__ == "__main__":
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        logger.error("OPENAI_API_KEY is not set in environment variables.")
        raise ValueError("OPENAI_API_KEY is not set in environment variables.")
    logger.info("OPENAI_API_KEY is set.")

    # Set up the state graph
    graph = StateGraph(ChatState)
    graph.add_node("chat", llm_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    
    # Set up memory saver
    memory = MemorySaver()
    
    app = graph.compile(checkpointer=memory)
    
    logger.info("=" * 60)
    logger.info("Starting chat with AI agent. Type 'exit' to quit, type 'reset' to start a new conversation.")
    logger.info("=" * 60)
    
    thread_id = str(uuid.uuid4())



    initial_system_message = SystemMessage(content="You are a helpful AI assistant.")
    
    chat_msgs = [initial_system_message]
    
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat. Goodbye!")
            break

        if user_input.lower() == "reset":
            logger.info("Resetting conversation.")
            thread_id = str(uuid.uuid4())
            chat_msgs = [initial_system_message]
            app.reset()
            continue
    
        if user_input.lower() == "exit":
            logger.info("Exiting chat. Goodbye!")
            break

        human_message = HumanMessage(content=user_input)
        chat_msgs.append(human_message)
        
        response = app.invoke(
            {"messages": chat_msgs}, config={"configurable": {"thread_id": thread_id}}
        )

        logger.info(f"AI: {response['messages'][-1].content}")
        # Reset chat messages for next turn, because we store all messages in memory
        chat_msgs = []
        
        