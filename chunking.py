from load_data import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunking():
    docs = load_pdf()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_docs = text_splitter.split_documents(docs)
    return split_docs
