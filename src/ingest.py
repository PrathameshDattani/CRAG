import os
import json
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore 

load_dotenv()

def load_openfda_json(file_path, max_records=100):
    """Parses the structured openFDA JSON structure."""
    print(f"1. Loading structured FDA JSON from {file_path}...")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Could not find the file at {file_path}")
        print("Please ensure your downloaded openFDA JSON file is named correctly and placed in data/raw/")
        return []
    
    documents = []
    # Extract data from the results array
    for item in data.get('results', [])[:max_records]:
        # Extract critical clinical data fields safely
        brand_name = item.get('openfda', {}).get('brand_name', ['Unknown Drug'])[0]
        indications = "\n".join(item.get('indications_and_usage', ['Not provided']))
        warnings = "\n".join(item.get('warnings', ['Not provided']))
        dosage = "\n".join(item.get('dosage_and_administration', ['Not provided']))
        
        # Format a clean, highly contextual text block for the embedding model
        content = f"DRUG NAME: {brand_name}\n\nINDICATIONS AND USAGE:\n{indications}\n\nWARNINGS:\n{warnings}\n\nDOSAGE:\n{dosage}"
        
        doc = Document(
            page_content=content,
            metadata={"source": brand_name, "type": "fda_drug_label"}
        )
        documents.append(doc)
        
    return documents

def build_vector_db():
    # Make sure this matches the filename inside your data/raw/ directory
    # Point to the file INSIDE the nested folder
    file_path = "../data/raw/drug-label-0001-of-0013.json/drug-label-0001-of-0013.json" 
    
    documents = load_openfda_json(file_path)
    if not documents:
        return

    print("2. Chunking JSON Text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"-> Created {len(chunks)} semantic chunks.")

    print("3. Initializing Local GPU Embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda'} 
    )

    print("4. Pushing vectors to Dockerized Qdrant...")
    # Updated constructor method for modern QdrantVectorStore class
    qdrant = QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        url="http://localhost:6333", 
        collection_name="fda_clinical_guidelines",
    )
    
    print("✅ JSON Ingestion Complete! Vector Database is primed and persistent.")
    return qdrant

if __name__ == "__main__":
    # Standardize script execution context relative to file path
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    build_vector_db()