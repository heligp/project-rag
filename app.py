from langchain.tools import tool
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
import gradio as gr
import os
import chromadb

load_dotenv()

model = init_chat_model("gpt-4.1")
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
client = chromadb.PersistentClient(path="./vector_db")


vector_store_from_client = Chroma(
    client=client,
    collection_name="chroma.sqlite3",
    embedding_function=embeddings,
)

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store_from_client.similarity_search(query, k=5)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context]



# If desired, specify custom instructions
prompt = (
    "You have access to a tool that retrieves context from a Insurellm. "
    "Use the tool to help answer user queries."
)
agent = create_agent(model, tools, system_prompt=prompt)


def chat(question, history):
    answers = [x for x in agent.stream({"messages": [{"role": "user", "content": question}]} )] 
    return  answers[-1]['model']['messages'][-1].content

demo = gr.ChatInterface(chat)
demo.launch(inbrowser=True, server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))