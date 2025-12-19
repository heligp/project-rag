from langgraph.checkpoint.memory import InMemorySaver  
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma 
from dotenv import load_dotenv
import gradio as gr

load_dotenv()
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="vector_db")

@tool
def get_info(query: str) -> str:
    """Get relevant document from the vector store."""
    results = vector_store.similarity_search(query, k=10)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in results
    )
    print("RESULTS",results)
    return serialized, results

agent = create_agent("gpt-4o-mini", 
                    tools = [get_info], 
                    checkpointer=InMemorySaver())

def chat(question, history):
    response = agent.invoke({"messages": [{"role": "user", "content": question}]},
                            {"configurable": {"thread_id": "1"}})
    return  response['messages'][-1].content

demo = gr.ChatInterface(chat)
demo.launch(inbrowser=True, server_name="0.0.0.0", server_port=7860)