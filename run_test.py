"""Runs every question in results.csv with no chat history.

Saves the bot's answers and the chunks it retrieved to test_output.csv.
Uses the same settings as rag_app.py. results.csv is never changed.
"""
import csv
import sys

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def read_rows(path):
    for enc in ("utf-8-sig", "cp1252"):  # Excel may save either one
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    sys.exit("Could not read results.csv")


rows = [r for r in read_rows("results.csv") if (r.get("question") or "").strip()]
if not rows:
    sys.exit("No questions found in results.csv")

print("Loading document...")
chunks = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=100, length_function=len
).split_documents(PyPDFLoader("data/sample.pdf").load())
store = FAISS.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Same prompt as rag_app.py
prompt = PromptTemplate(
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

Answer:""",
)
chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0) | StrOutputParser()

out = []
for r in rows:
    q = r["question"].strip()
    found = retriever.invoke(q)
    answer = chain.invoke({
        "context": "\n\n".join(c.page_content for c in found),
        "question": q,
        "chat_history": "",
    })
    print(f"\n[{r['pair']} {r['version']}] {q}\n  Bot: {answer}")
    print("  Pages searched:", ", ".join(str(c.metadata["page"] + 1) for c in found))
    row = {"pair": r["pair"], "version": r["version"], "question": q, "bot_answer": answer}
    for i, c in enumerate(found, 1):
        row[f"source_{i}"] = f"[Page {c.metadata['page'] + 1}] {c.page_content}"
    out.append(row)

try:
    with open("test_output.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
except PermissionError:
    sys.exit("\nClose test_output.csv in Excel, then run this again.")
print("\nSaved to test_output.csv")
