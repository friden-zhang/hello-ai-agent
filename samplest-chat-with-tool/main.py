import os
from typing import Annotated
from typing_extensions import TypedDict
from loguru import logger
from dotenv import load_dotenv


# LangGraph imports would go here
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

# Langchain and OpenAI imports would go here
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool

# Load environment variables from .env file
load_dotenv()

# Define the structure of the chat state
class ChatState(TypedDict):
    # TODO: Annotated means ?
    messages: Annotated[list[BaseMessage], add_messages] # use add_messages to append messages, not overwrite
  
  
@tool
def get_weather(city: str, country: str) -> str:
    """Get the current weather for a given city and country."""
    # In a real implementation, this function would call a weather API.
    return f"The current weather in {city}, {country} is sunny with a temperature of 25°C."
  
# Define a LLM chat model with tool support
tools = [get_weather]
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
llm = ChatOpenAI(model=LLM_MODEL, temperature=0.3)
llm_with_tools = llm.bind_tools(tools)

def llm_node(state: ChatState) -> dict:
    """Function to interact with the LLM chat model."""
    messages = state["messages"]
    ai_message = llm_with_tools.invoke(messages)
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
  graph.add_node("tools", ToolNode(tools))
  graph.add_edge(START, "chat")
  graph.add_conditional_edges("chat", tools_condition)
  graph.add_edge("tools", "chat")
  graph.add_edge("chat", END)

  app = graph.compile()

  logger.info("=" * 60)
  logger.info("Starting chat with AI agent. Type 'exit' to quit, type 'reset' to start a new conversation.")
  logger.info("=" * 60)
  
  while True:
    user_input = input("User: ")
    if user_input.lower() == "exit":
        break

    response = app.invoke(
        {"messages": [HumanMessage(content=user_input)]}    )
    ai_message = response["messages"][-1]
    
    logger.info(f"AI: {ai_message.content}")