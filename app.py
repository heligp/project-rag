# app_gradio.py - Versión LCEL para LangChain 1.0
import os
from dotenv import load_dotenv
import gradio as gr

load_dotenv()

# --- Importaciones CORRECTAS para LangChain v1.x ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# --- 1. Inicializar componentes ---
# Cargar el vector store existente
vectorstore = Chroma(
    persist_directory="vector_db",
    embedding_function=OpenAIEmbeddings()
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# Inicializar el modelo de lenguaje
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

# --- 2. Construir la cadena RAG con LCEL (Reemplazo de create_history_aware_retriever) ---

# 2.1 Función para obtener el historial y usarlo en la reformulación
def condense_question(input_data: dict):
    """
    Toma la entrada del usuario y el historial de chat, y genera una
    pregunta reformulada para la búsqueda.
    """
    from langchain_core.messages import get_buffer_string
    
    chat_history = input_data.get("chat_history", [])
    question = input_data.get("input", "")
    
    if not chat_history:
        # Si no hay historial, usar la pregunta original
        return question
    
    # Reformular la pregunta basada en el historial
    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", "Dada la siguiente conversación y una pregunta de seguimiento, reformula la pregunta para que sea independiente. Mantén el idioma original."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    condense_chain = condense_prompt | llm | StrOutputParser()
    
    # Convertir historial a formato de string para el prompt
    history_str = get_buffer_string(chat_history)
    
    return condense_chain.invoke({
        "chat_history": history_str,
        "question": question
    })

# 2.2 Cadena para recuperar documentos basados en la pregunta reformulada
retrieve_docs = RunnablePassthrough.assign(
    # Reformular la pregunta primero
    standalone_question=RunnableLambda(condense_question)
).assign(
    # Luego recuperar documentos relevantes
    context=lambda x: retriever.invoke(x["standalone_question"])
)

# 2.3 Prompt y cadena para generar la respuesta final
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """Eres un asistente experto de Insurellm. Responde la pregunta del usuario basándote en el siguiente contexto.
     Si la respuesta no está en el contexto, di amablemente que no tienes esa información.
     
     Contexto:
     {context}
     
     Responde en español y sé conciso."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Cadena completa de generación de respuesta
generate_answer = RunnablePassthrough.assign(
    # Primero recuperar documentos
    context=lambda x: retriever.invoke(
        condense_question({"input": x["input"], "chat_history": x.get("chat_history", [])})
    )
).assign(
    # Luego generar respuesta
    answer=qa_prompt | llm | StrOutputParser()
)

# --- 3. Configurar gestión de historial conversacional ---
# Almacén simple en memoria para el historial por sesión
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# Envolver la cadena con gestión de historial
conversational_rag_chain = RunnableWithMessageHistory(
    generate_answer,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

# --- 4. Función adaptadora para Gradio ---
def predict(message: str, history: list, session_id: str = "default_session"):
    """
    Función que Gradio llamará para cada mensaje.
    """
    try:
        # Ejecutar la cadena conversacional
        result = conversational_rag_chain.invoke(
            {"input": message},
            config={"configurable": {"session_id": session_id}}
        )
        
        # Extraer la respuesta
        answer = result.get("answer", "No se pudo generar una respuesta.")
        
        # Asegurarse de devolver un string
        return str(answer) if not isinstance(answer, str) else answer
        
    except Exception as e:
        print(f"Error en la cadena: {e}")
        return f"Lo siento, ocurrió un error: {str(e)}"

# --- 5. Crear y lanzar la interfaz de Gradio ---
demo = gr.ChatInterface(
    fn=predict,
    title="Asistente RAG - Insurellm (LCEL)",
    description="Chatbot con memoria conversacional. Pregunta sobre la empresa, productos, empleados o contratos.",
    examples=[
        "¿Qué es Insurellm?",
        "¿Cuántos empleados tiene?",
        "Cuéntame sobre el producto Carllm",
        "¿Qué tipos de contratos maneja la empresa?"
    ],
    chatbot=gr.Chatbot(height=400),
    textbox=gr.Textbox(placeholder="Escribe tu pregunta aquí...", container=False, scale=7),
    submit_btn="Enviar"
)

if __name__ == "__main__":
    # Configuración para Cloud Run
    server_host = os.getenv("HOST", "0.0.0.0")
    server_port = int(os.getenv("PORT", "7860"))
    
    print(f"Iniciando servidor en http://{server_host}:{server_port}")
    demo.launch(
        server_name=server_host,
        server_port=server_port,
        share=False,
        show_error=True
    )