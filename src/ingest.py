import os
import json
from glob import glob
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing_extensions import List, TypedDict
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain

#INDEXING
#load and chunk data
pdf_paths = glob("../data/pdf/*.pdf")
docs = []

for path in pdf_paths:
    loader = PyPDFLoader(
        file_path=path
    )
    docs.extend(loader.load())
    
print(f"<-----Loaded {len(docs)} docs.----->")

document_splitter = RecursiveCharacterTextSplitter()
chunks = document_splitter.split_documents(docs)

os.makedirs("../artifacts", exist_ok=True)

chunks_json = [
    {"text": chunk.page_content, "metadata": chunk.metadata}
    for chunk in chunks
]

with open("../artifacts/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks_json,f,ensure_ascii=False,indent=2)

print(f"<-----Saved {len(chunks_json)} chunks to ../artifacts/chunks.json----->")

#embed
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True} # normalized embeddings coz wanted to use IndexFlatIP
embedding_model = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

#no need for this snippet as we are using in the Qdrant.from_documents
# chunk_texts = [chunk.page_content for chunk in chunks] #used this instead of only chunks because of .replace() issue
# embeddings = embedding_model.embed_documents(chunk_texts)
# print(f"Generated {len(embeddings)} embeddings.")
# print(f"The dimension of each embedding vector is: {len(embeddings[0])}")

#store
client = QdrantClient(":memory:")
qdrant = Qdrant.from_documents(
    documents=chunks,
    embedding=embedding_model,
    location=":memory:",  # or path to persist
    collection_name="docs",
)
#retrieval and generation

#basic retriever for debugging
# retriever = qdrant.as_retriever()
# query = "What is the maximum number of hours a 15-year-old can work on a school day?"
# relevant_docs = retriever.invoke(query)

# print(f"Found {len(relevant_docs)} relevant documents for the query: '{query}'\n")
# for i, doc in enumerate(relevant_docs):
#     print(f"--- Document {i+1} ---\n")
#     print(doc.page_content)
#     print("\n")

system_prompt = (
    "You are an assistant who answers questions using only the provided context. "
    "If you're unsure, say you don't know. Cite page and document."
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}\n\nContext:\n{context}")
])
llm = ChatOllama(model="llama3:latest", temperature=0)
doc_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)

retrieval_chain = create_retrieval_chain(retriever=qdrant.as_retriever(), combine_docs_chain=doc_chain)

query = "What is the maximum number of hours a 15-year-old can work on a school day?"
result = retrieval_chain.invoke({"input": query})

with open("../artifacts/answer.txt", "w", encoding="utf-8") as f:
    f.write(str(result))

# to get sources to cite
answer_text = result['answer']
citations = []

for doc in result['context']:
    metadata = doc.metadata #since it is Document() object it will give error when we use doc["metadata"]
    citation = f"{metadata['title']}, page {metadata.get('page', '?')}, {metadata.get('source', '')}"
    citations.append(citation)

# Combine answer + citations
final_output = f"{answer_text}\n\nSources:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(citations))

print(final_output)