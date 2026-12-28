from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver


from langchain_core.messages import SystemMessage, BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import merge_configs
from langchain_core.runnables import RunnableConfig



from os import getenv
from dotenv import load_dotenv, find_dotenv
from typing import TypedDict, Annotated
from pydantic import SecretStr
from uuid import uuid7
from json import dumps

load_dotenv(find_dotenv())

model = ChatOpenAI(
    model="vibeconde-claude-sonnet-5-5-medium",
    api_key=SecretStr(getenv("LITELLM_API_KEY") or ""),
    base_url=getenv("LITELLM_BASE_URL"),
    streaming=True,
    stream_usage=True
)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    
    
def agent_node(state:AgentState):
    with open('system_prompt.txt', mode='r', encoding='utf-8') as file:
        system_prompt = SystemMessage(
            content=file.read()
        )
        
    response = model.invoke([system_prompt] + state['messages'])
    return {"messages": [response]}
    
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)

graph.add_edge(START, "agent")
graph.add_edge('agent', END)


if __name__ == "__main__":
    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)

    initial_input: AgentState = {
        "messages": [
            HumanMessage(content="What is philosophy?")
        ]
    }
    
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid7())}}
    usage_cb = UsageMetadataCallbackHandler()
    
    run_config = merge_configs(config, {"callbacks": [usage_cb]})

    for part in app.stream(initial_input, stream_mode="messages", version='v2', config=run_config):
        type = part['type']
        namespace = part['ns']
        
        if type == 'messages':
            token, metadata = part['data']
            if isinstance(token,AIMessage):
                print(token.content, end="", flush=True)
                
    token_metadata = usage_cb.usage_metadata
    print(f"Token Usage:\n{dumps(token_metadata, indent=4)}")
                
    