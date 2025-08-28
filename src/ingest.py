import os
import json
from glob import glob
from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing_extensions import List, TypedDict
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient

#INDEXING
#load and chunk data
pdf_paths = glob("../data/pdf/*.pdf")
docs = []

for path in pdf_paths:
    loader = PyPDFLoader(
        file_path=path
    )
    docs.extend(loader.load())
    
print(docs[0].metadata)

document_splitter = RecursiveCharacterTextSplitter()
chunks = document_splitter.split_documents(docs)

os.makedirs("../artifacts", exist_ok=True)

chunks_json = [
    {"text": chunk.page_content, "metadata": chunk.metadata}
    for chunk in chunks
]

with open("../artifacts/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks_json,f,ensure_ascii=False,indent=2)

print(f"Saved {len(chunks_json)} chunks to ../artifacts/chunks.json")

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
#retrieval


#generation