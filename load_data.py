from langchain_community.document_loaders import PyPDFLoader


def load_pdf():
    file_path = "Django for APIs Build Web APIs with Python  Django (William S. Vincent).pdf"
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    return docs
