from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader, WebBaseLoader
from dotenv import load_dotenv
from typing import List, Dict, Any
from collections import Counter
import re, json

load_dotenv()

# Delay embeddings initialization until runtime after OPENAI_API_KEY is provided

def create_vector_db_from_documents(documents: List[Document]) -> FAISS:
    """Create vector database from a list of documents"""
    try:
        if not documents:
            raise Exception("No documents provided.")
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=100,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        
        # Initialize embeddings lazily to avoid requiring OPENAI_API_KEY at import time
        local_embeddings = OpenAIEmbeddings()
        # Create vector database
        db = FAISS.from_documents(chunks, local_embeddings)
        
        return db
        
    except Exception as e:
        raise Exception(f"Failed to create vector database: {str(e)}")

def load_pdf_file(file_path: str) -> List[Document]:
    """Load PDF file and return documents"""
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents
    except Exception as e:
        raise Exception(f"Failed to load PDF file: {str(e)}")

def load_text_file(file_path: str) -> List[Document]:
    """Load text file and return documents"""
    try:
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        return documents
    except Exception as e:
        raise Exception(f"Failed to load text file: {str(e)}")

def load_markdown_file(file_path: str) -> List[Document]:
    """Load markdown file and return documents"""
    try:
        loader = UnstructuredMarkdownLoader(file_path)
        documents = loader.load()
        return documents
    except Exception as e:
        raise Exception(f"Failed to load markdown file: {str(e)}")

def load_web_url(url: str) -> List[Document]:
    """Load content from web URL and return documents"""
    try:
        loader = WebBaseLoader(url)
        documents = loader.load()
        return documents
    except Exception as e:
        raise Exception(f"Failed to load web content: {str(e)}")

def load_manual_text(text: str, source: str = "Manual Input") -> List[Document]:
    """Load manually entered text and return documents"""
    try:
        document = Document(page_content=text, metadata={"source": source})
        return [document]
    except Exception as e:
        raise Exception(f"Failed to load manual text: {str(e)}")

def get_supported_file_types():
    """Return list of supported file types"""
    return {
        "PDF": [".pdf"],
        "Text": [".txt", ".md", ".markdown"],
        "Web URL": ["http://", "https://"],
        "Manual Text": ["manual"]
    }

def detect_file_type(file_path_or_url: str) -> str:
    """Detect file type based on extension or URL"""
    if file_path_or_url.startswith(("http://", "https://")):
        return "web"
    elif file_path_or_url.lower().endswith(".pdf"):
        return "pdf"
    elif file_path_or_url.lower().endswith((".txt", ".md", ".markdown")):
        return "text"
    else:
        return "unknown"

def load_document(file_path_or_url: str) -> List[Document]:
    """Load document based on file type"""
    file_type = detect_file_type(file_path_or_url)
    
    if file_type == "pdf":
        return load_pdf_file(file_path_or_url)
    elif file_type == "text":
        return load_text_file(file_path_or_url)
    elif file_type == "web":
        return load_web_url(file_path_or_url)
    else:
        raise Exception(f"Unsupported file type: {file_type}")

def get_response_from_query(db: FAISS, query: str, k: int = 4) -> str:
    """Get response from vector database using query"""
    try:
        docs = db.similarity_search(query, k=k)
        docs_page_content = "\n\n".join([doc.page_content for doc in docs])

        llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.1)

        prompt = PromptTemplate(
            input_variables=["question", "docs"],
            template="""
            You are a helpful assistant that can answer questions about documents 
            based on the provided text content.
            
            Answer the following question: {question}
            By searching the following text: {docs}
            
            Only use the factual information from the provided text to answer the question.
            
            If you feel like you don't have enough information to answer the question, 
            say "I don't have enough information in the provided documents to answer this question."
            
            Your answers should be clear, detailed, and helpful.
            
            If the question is not related to the document content, politely explain that 
            you can only answer questions about the provided documents.
            """,
        )

        chain = prompt | llm
        response = chain.invoke({"question": query, "docs": docs_page_content})

        # Handle different response types
        if hasattr(response, 'content'):
            return response.content
        else:
            return str(response)
        
    except Exception as e:
        raise Exception(f"Failed to get response: {str(e)}")

def get_document_summary(db: FAISS) -> str:
    """Get a summary of the document content"""
    try:
        # Get a few representative chunks
        docs = db.similarity_search("summary overview main points", k=3)
        docs_page_content = "\n\n".join([doc.page_content for doc in docs])

        llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.1)

        prompt = PromptTemplate(
            input_variables=["docs"],
            template="""
            Please provide a concise summary of the following document content:
            
            {docs}
            
            The summary should include:
            1. Main topic or subject
            2. Key points or findings
            3. Important details
            
            Keep it under 200 words.
            """,
        )

        chain = prompt | llm
        response = chain.invoke({"docs": docs_page_content})

        # Handle different response types
        if hasattr(response, 'content'):
            return response.content
        else:
            return str(response)
        
    except Exception as e:
        return f"Could not generate summary: {str(e)}"

def analyze_document_topics(db: FAISS) -> Dict[str, Any]:
    """Analyze document topics and themes"""
    try:
        # Get representative chunks
        docs = db.similarity_search("main topics themes concepts", k=5)
        docs_page_content = "\n\n".join([doc.page_content for doc in docs])
        
        llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.1)
        
        prompt = PromptTemplate(
            input_variables=["docs"],
            template="""
            Analyze the following document content and identify:
            1. Main topics (3-5 topics)
            2. Key themes
            3. Important concepts
            
            Content: {docs}
            
            Return your analysis in JSON format:
            {{
                "main_topics": ["topic1", "topic2", "topic3"],
                "key_themes": ["theme1", "theme2"],
                "important_concepts": ["concept1", "concept2", "concept3"]
            }}
            """,
        )
        
        chain = prompt | llm
        response = chain.invoke({"docs": docs_page_content})
        
        # Parse JSON response
        if hasattr(response, 'content'):
            response_text = response.content
        else:
            response_text = str(response)
        
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            return {
                "main_topics": ["Analysis failed"],
                "key_themes": ["Unable to extract themes"],
                "important_concepts": ["Unable to extract concepts"]
            }
        
    except Exception as e:
        return {
            "main_topics": ["Error in analysis"],
            "key_themes": ["Error in analysis"],
            "important_concepts": ["Error in analysis"],
            "error": str(e)
        }

def get_document_statistics(db: FAISS) -> Dict[str, Any]:
    """Get comprehensive document statistics"""
    try:
        # Get all documents
        all_docs = db.similarity_search("", k=1000)  # Get as many as possible
        
        # Basic statistics
        total_chunks = len(all_docs)
        total_text = "\n".join([doc.page_content for doc in all_docs])
        
        # Text statistics
        word_count = len(total_text.split())
        char_count = len(total_text)
        avg_chunk_length = sum(len(doc.page_content) for doc in all_docs) / len(all_docs) if all_docs else 0
        
        # Analyze topics
        topics = analyze_document_topics(db)
        
        return {
            "total_chunks": total_chunks,
            "word_count": word_count,
            "character_count": char_count,
            "average_chunk_length": round(avg_chunk_length, 2),
            "topics_analysis": topics,
            "document_diversity": len(set(doc.metadata.get("source", "unknown") for doc in all_docs))
        }
        
    except Exception as e:
        return {
            "error": f"Failed to generate statistics: {str(e)}",
            "total_chunks": 0,
            "word_count": 0,
            "character_count": 0
        }

def search_similar_documents(db: FAISS, query: str, k: int = 5) -> List[Dict[str, Any]]:
    """Search for similar document chunks with metadata"""
    try:
        docs = db.similarity_search_with_score(query, k=k)
        
        results = []
        for doc, score in docs:
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "similarity_score": round(score, 4)
            })
        
        return results
        
    except Exception as e:
        return [{"error": f"Search failed: {str(e)}"}]
