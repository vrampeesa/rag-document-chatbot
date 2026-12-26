# RAG Document Chatbot

## What it does
A terminal chatbot that answers questions about a PDF. It finds the 3 most relevant chunks of the document and asks GPT-4o-mini to answer from them. Type `sources` to see the chunks behind the last answer.

Built with Python, LangChain, OpenAI embeddings (`text-embedding-3-small`), FAISS and PyPDF.

## How to run it
1. Install the packages: `pip install -r requirements.txt`
2. Create a file named `.env` with one line: `OPENAI_API_KEY=your-key-here`
3. Put a PDF at `data/sample.pdf`
4. Run `python rag_app.py`
5. Ask questions. Type `sources` to see sources, or `exit` to quit.

Running it uses the OpenAI API, which costs a small amount.

## What I learned
RAG sounded way more complicated than it actually is before I built this. At the end of the day, it's just grabbing the right parts of a document and passing them to the model along with the question. Chunking finally clicked for me once I saw the same lines repeat at the end of one chunk and the start of the next. Most of my time actually went to little things, like OneDrive moving my Desktop folder, accidentally using a PDF loader for a Word file, and LangChain imports that had moved. I followed a guided build with Claude, so next I want to test how often the bot actually gets the answers right.

## Limitations
- Retrieval uses only the latest question, so follow-ups like "how long was he there?" can pull the wrong chunks.
- The index is rebuilt on every run.
- The prompt tells the model to answer only from the document, but it can still make things up.
- Answer accuracy has not been measured yet.

## AI help and sources
I built this in May 2026 as a guided learning project with Claude (Anthropic). Claude wrote the code and explained each step. I set it up, ran it and worked through the errors with its help. Claude also helped write this README.
