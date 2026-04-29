import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from langchain_core.tools import tool

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_CLUSTER_URL = os.getenv("QDRANT_CLUSTER_URL")

genai_client = genai.Client(api_key=GEMINI_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_CLUSTER_URL, api_key=QDRANT_API_KEY)

COLLECTION_NAME = "pdf_chunks"

@tool
def search_book_knowledge(query: str) -> str:
    """
    Searches the PDF vector database for the given query. 
    Use this tool whenever the user asks a question about the book's content.
    Returns relevant text passages directly from the book.
    """
    try:
        # Create embedding for the query
        result = genai_client.models.embed_content(
            model="gemini-embedding-2",
            contents=query
        )
        query_vector = result.embeddings[0].values
        
        # Search qdrant for the most relevant chunks
        search_results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=4
        )
        
        # Concatenate retrieved texts
        if not search_results.points:
            return "No relevant information found in the book."
            
        texts = []
        for hit in search_results.points:
            chunk_text = hit.payload.get("text", "")
            metadata = hit.payload.get("metadata", {})
            texts.append(f"Excerpt:\n{chunk_text}\nMetadata: {metadata}")
            
        return "\n\n--- Book Excerpt ---\n\n".join(texts)
    
    except Exception as e:
        return f"Error occurred while searching the database: {e}"


# Export tools exactly how your other project does
tools = [
    search_book_knowledge
]
