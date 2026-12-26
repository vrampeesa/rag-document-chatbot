# rag_app.py

import os
from dotenv import load_dotenv
load_dotenv()

# ---- STEP 1: LOAD DOCUMENT ----
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("⏳ Loading your document...")
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# ---- STEP 2: CHUNKING ----
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
)
chunks = text_splitter.split_documents(documents)

# ---- STEP 3 & 4: EMBEDDINGS + VECTOR STORE ----
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

print("⏳ Creating vector store...")
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small")
)

# ---- STEP 5: RETRIEVER ----
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# ---- STEP 6: LLM + PROMPT ----
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

prompt_template = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""
You are a helpful assistant that answers questions about 
a document. Answer based only on the context 
provided. If the answer is not in the context, say 
"I don't have that information in the document."

Previous conversation:
{chat_history}

Context from document:
{context}

Question: {question}

Answer:"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ---- STEP 7: INTERACTIVE CHATBOT ----
print("\n" + "="*60)
print("🤖 RAG Chatbot — Ask me anything about your document!")
print("   Type 'exit' to quit")
print("   Type 'sources' after any answer to see where it came from")
print("="*60 + "\n")

# Store conversation history
chat_history = []
last_retrieved_chunks = []

while True:
    # Get user input
    user_input = input("You: ").strip()

    # Exit condition
    if user_input.lower() == "exit":
        print("\n👋 Goodbye! Great job building your first RAG!")
        break

    # Show sources from last answer
    if user_input.lower() in ("source", "sources"):
        if last_retrieved_chunks:
            print("\n📄 Sources used for last answer:")
            for i, chunk in enumerate(last_retrieved_chunks):
                print(f"\n[Source {i+1}] Page {chunk.metadata['page']+1}:")
                print(chunk.page_content)
            print()
        else:
            print("No sources yet — ask a question first!\n")
        continue

    # Skip empty input
    if not user_input:
        continue

    # Format chat history for the prompt
    history_text = ""
    for human, ai in chat_history:
        history_text += f"Human: {human}\nAssistant: {ai}\n"

    # Retrieve relevant chunks
    last_retrieved_chunks = retriever.invoke(user_input)
    context = format_docs(last_retrieved_chunks)

    # Generate answer
    chain = (
        prompt_template
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke({
        "context": context,
        "question": user_input,
        "chat_history": history_text
    })

    print(f"\n🤖 {answer}\n")
    print("💡 Tip: type 'sources' to see where this answer came from\n")

    # Save to chat history (keep last 5 exchanges)
    chat_history.append((user_input, answer))
    if len(chat_history) > 5:
        chat_history.pop(0)