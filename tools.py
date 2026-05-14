import os
import requests
import tempfile
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Store vectorstore globally so it's initialized only once per session
_VECTORSTORE = None

def get_vectorstore():
    global _VECTORSTORE
    if _VECTORSTORE is not None:
        return _VECTORSTORE

    pdf_url = "https://cdn.visionias.in/value_added_material/5ca16-polity.pdf"
    
    try:
        # Download the PDF
        response = requests.get(pdf_url, timeout=30)
        response.raise_for_status()
        
        # Save locally to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(response.content)
            tmp_path = tmp_file.name
            
        # Load the document
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        
        # Chunking
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(docs)
        
        # Using HuggingFace Embeddings (No API key required)
        from langchain_huggingface import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Store in local ChromaDB
        db_dir = os.path.join(os.getcwd(), "chroma_db")
        _VECTORSTORE = Chroma.from_documents(chunks, embeddings, persist_directory=db_dir)
        
        # Cleanup temporary file
        os.remove(tmp_path)
        
        return _VECTORSTORE
    except Exception as e:
        print(f"Error initializing vector store: {e}")
        return None

@tool
def get_current_weather(city: str) -> str:
    """Get the current weather for a given city."""
    try:
        # Step 1: Geocoding API to get lat/lon
        geocode_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&language=en&format=json&count=1"
        geo_response = requests.get(geocode_url, timeout=10)
        geo_response.raise_for_status()
        geo_data = geo_response.json()
        
        if not geo_data or not geo_data.get("results"):
            return "Error: City not found or API down"
            
        lat = geo_data["results"][0]["latitude"]
        lon = geo_data["results"][0]["longitude"]
        
        # Step 2: Forecast API
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        weather_response = requests.get(weather_url, timeout=10)
        weather_response.raise_for_status()
        weather_data = weather_response.json()
        
        current_weather = weather_data.get("current_weather", {})
        if not current_weather:
            return "Error: City not found or API down"
            
        temp = current_weather.get("temperature")
        windspeed = current_weather.get("windspeed")
        return f"The current weather in {city} is {temp}°C with a wind speed of {windspeed} km/h."
    except Exception:
        return "Error: City not found or API down"

@tool
def search_polity_document(query: str) -> str:
    """Search the Indian Polity document for answers to a given query."""
    try:
        vs = get_vectorstore()
        if not vs:
            return "Error: Document could not be loaded or processed."
            
        # Perform similarity search returning relevance scores
        results = vs.similarity_search(query, k=5)
        context = "\n\n".join([doc.page_content for doc in results])
        return f"Context from document:\n{context}\n\nNOTE TO AGENT: If the exact answer is not in this context, DO NOT guess. Reply that the document doesn't contain the answer."
        
        if not results:
            return "No relevant information found in the document."
            
        # Similarity score threshold
        THRESHOLD = 0.70 
        relevant_chunks = [doc.page_content for doc, score in results if score >= THRESHOLD]
        
        if not relevant_chunks:
            return "No relevant information found in the document."
            
        return "\n\n".join(relevant_chunks)
    except Exception:
        return "No relevant information found in the document."
