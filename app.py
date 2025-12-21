import os
import gradio as gr
from fastapi import FastAPI

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


from dotenv import load_dotenv
load_dotenv(override=True)

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not set")
os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"].strip()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="vector_db"
)

@tool
def get_info(query: str) -> str:
    """Retrieves information from the vector store."""
    results = vector_store.similarity_search(query, k=10)
    serialized = "\n\n".join(
        f"Source: {doc.metadata}\nContent: {doc.page_content}"
        for doc in results
    )
    return serialized

agent = create_agent(
    "gpt-4o-mini",
    tools=[get_info],
    checkpointer=InMemorySaver()
)

def chat(question, history):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": "1"}}
    )
    return response["messages"][-1].content

demo = gr.ChatInterface(chat)

app = FastAPI()
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
