import streamlit as st
import streamlit.components.v1 as components
import document_rag_helper as drh
import tempfile
import os, json, base64
from datetime import datetime

# Helpers for safe state updates from callbacks
def clear_query_input():
    if 'query_input' in st.session_state:
        st.session_state['query_input'] = ""

def set_query_input(value: str):
    st.session_state['query_input'] = value

st.set_page_config(
    page_title="Document RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .query-history-item {
        background: #e9ecef;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        cursor: pointer;
    }
    .query-history-item:hover {
        background: #dee2e6;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Main header with gradient
st.markdown("""
<div class="main-header">
    <h1>📚 Document RAG Assistant</h1>
    <p>Upload documents, paste text, or enter URLs to create a knowledge base and ask questions!</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'document_metadata' not in st.session_state:
    st.session_state.document_metadata = {}

# Sidebar for document input
with st.sidebar:
    st.header("📄 Document Input")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Upload File", "Paste Text", "Web URL", "Multiple Files"],
        help="Select how you want to provide your content"
    )
    
    # File upload
    if input_method == "Upload File":
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'txt', 'md'],
            help="Supported formats: PDF, TXT, MD"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            st.success(f"✅ File uploaded: {uploaded_file.name}")
    
    # Multiple files upload
    elif input_method == "Multiple Files":
        uploaded_files = st.file_uploader(
            "Choose multiple files",
            type=['pdf', 'txt', 'md'],
            accept_multiple_files=True,
            help="Upload multiple documents at once"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} files uploaded")
            for file in uploaded_files:
                st.write(f"• {file.name}")
    
    # Text input
    elif input_method == "Paste Text":
        manual_text = st.text_area(
            "Paste your text here:",
            height=200,
            placeholder="Enter or paste your text content here..."
        )
    
    # Web URL input
    elif input_method == "Web URL":
        web_url = st.text_input(
            "Enter web URL:",
            placeholder="https://example.com/article"
        )
    
    # Document management section
    if st.session_state.documents:
        st.markdown("---")
        st.subheader("📚 Loaded Documents")
        for i, doc_info in enumerate(st.session_state.document_metadata.items()):
            doc_name, metadata = doc_info
            with st.expander(f"📄 {doc_name}"):
                st.write(f"**Type:** {metadata.get('type', 'Unknown')}")
                st.write(f"**Size:** {metadata.get('size', 'Unknown')}")
                st.write(f"**Chunks:** {metadata.get('chunks', 'Unknown')}")
                if st.button(f"🗑️ Remove", key=f"remove_{i}"):
                    # Remove document logic here
                    pass

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Ask Questions")
    
    # Query input with suggestions
    query = st.text_input(
        "What would you like to know?",
        placeholder="Ask a question about your document...",
        key="query_input"
    )
    
    # OpenAI API Key
    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Enter your OpenAI API key to enable AI responses"
    )
    
    # Submit button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn1:
        submit_button = st.button("🔍 Get Answer", type="primary", use_container_width=True)
    with col_btn2:
        clear_button = st.button("🗑️ Clear", use_container_width=True, on_click=clear_query_input)
    with col_btn3:
        export_button = st.button("📤 Export", use_container_width=True)
    
    # Container to render the answer within the left column
    answer_container = st.container()
    # Placeholders at the top of left column for status, progress, and answer
    status_placeholder = answer_container.empty()
    progress_placeholder = answer_container.empty()
    answer_placeholder = answer_container.empty()

    # Render persisted answer if exists (prevents clearing on right-column actions)
    if st.session_state.get("last_answer"):
        with answer_placeholder.container():
            st.markdown("---")
            st.subheader("🤖 Answer:")
            st.write(st.session_state.get("last_answer"))
            st.subheader("📚 Source Information:")
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Source", st.session_state.get("last_source", "-"))
            with col_info2:
                st.metric("Chunks Used", 4)
            with col_info3:
                total_chunks_display = "-"
                if 'db' in st.session_state and st.session_state.db is not None and st.session_state.get("last_query"):
                    try:
                        total_chunks_display = len(st.session_state.db.similarity_search(st.session_state.get("last_query"), k=100))
                    except Exception:
                        total_chunks_display = "-"
                st.metric("Total Chunks", total_chunks_display)

with col2:
    st.header("📊 Document Info")
    
    # Document summary area
    if 'db' in st.session_state and st.session_state.db is not None:
        st.success('✅ Document loaded successfully!')
        
        if st.button("📝 Generate Summary", use_container_width=True):
            with st.spinner("Generating summary..."):
                try:
                    summary = drh.get_document_summary(st.session_state.db)
                    st.text_area("Document Summary:", summary, height=200)
                except Exception as e:
                    st.error(f"Error generating summary: {e}")
    else:
        st.info("No document loaded yet.")
    
    # Query History
    st.markdown("---")
    st.subheader("📝 Query History")
    
    if st.session_state.query_history:
        for i, history_item in enumerate(reversed(st.session_state.query_history[-5:])):  # Show last 5 queries
            with st.expander(f"Query {len(st.session_state.query_history) - i}: {history_item['query'][:50]}..."):
                st.write(f"**Query:** {history_item['query']}")
                st.write(f"**Time:** {history_item['timestamp']}")
                if st.button(f"🔄 Reuse", key=f"reuse_{i}"):
                    set_query_input(history_item['query'])
                    st.rerun()
    else:
        st.info("No queries yet. Ask a question to see history here!")
    
    # Quick Actions
    st.markdown("---")
    st.subheader("⚡ Quick Actions")
    
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.query_history = []
        st.rerun()
    
    if st.button("📊 Document Stats", use_container_width=True):
        if 'db' in st.session_state and st.session_state.db is not None:
            with st.spinner("Analyzing document..."):
                try:
                    stats = drh.get_document_statistics(st.session_state.db)
                    
                    st.subheader("📈 Document Statistics")
                    
                    # Basic stats
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Chunks", stats.get("total_chunks", 0))
                    with col2:
                        st.metric("Word Count", f"{stats.get('word_count', 0):,}")
                    with col3:
                        st.metric("Avg Chunk Length", f"{stats.get('average_chunk_length', 0):.0f}")
                    
                    # Topics analysis
                    if stats.get("topics_analysis"):
                        topics = stats["topics_analysis"]
                        st.subheader("📚 Document Analysis")
                        
                        if topics.get("main_topics"):
                            st.write("**Main Topics:**")
                            for topic in topics["main_topics"]:
                                st.write(f"• {topic}")
                        
                        if topics.get("document_type"):
                            st.write(f"**Document Type:** {topics['document_type']}")
                        
                        if topics.get("complexity_level"):
                            st.write(f"**Complexity Level:** {topics['complexity_level']}")
                    
                except Exception as e:
                    st.error(f"Error generating statistics: {e}")

# Handle export button (direct download)
if export_button and st.session_state.query_history:
    export_data = {
        "queries": st.session_state.query_history,
        "export_time": datetime.now().isoformat(),
        "total_queries": len(st.session_state.query_history)
    }
    json_data = json.dumps(export_data, indent=2, ensure_ascii=False)
    b64 = base64.b64encode(json_data.encode("utf-8")).decode()
    file_name = f"query_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    components.html(
        f'''<a id="__auto_download__" href="data:application/json;base64,{b64}" download="{file_name}"></a>
        <script>document.getElementById("__auto_download__").click();</script>''',
        height=0
    )

# Process documents and answer questions
if submit_button:
    if not openai_api_key:
        st.error('Please enter your OpenAI API key.')
        st.stop()
    
    if not query:
        st.error('Please enter a question.')
        st.stop()
    
    # Set API key
    os.environ["OPENAI_API_KEY"] = openai_api_key
    
    try:
        documents = []
        source = ""
        
        # Process based on input method
        if input_method == "Upload File" and 'uploaded_file' in locals():
            documents = drh.load_document(tmp_file_path)
            source = uploaded_file.name
            
        elif input_method == "Multiple Files" and 'uploaded_files' in locals():
            all_documents = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                file_documents = drh.load_document(tmp_file_path)
                all_documents.extend(file_documents)
                os.unlink(tmp_file_path)  # Clean up temp file
            
            documents = all_documents
            source = f"Multiple files ({len(uploaded_files)} files)"
            
        elif input_method == "Paste Text" and manual_text:
            documents = drh.load_manual_text(manual_text, "Manual Text Input")
            source = "Manual Text Input"
            
        elif input_method == "Web URL" and web_url:
            documents = drh.load_web_url(web_url)
            source = web_url
        
        if not documents:
            st.error('Please provide some content first.')
            st.stop()
        
        # Create vector database with progress bar (top-left placeholders)
        progress_bar = progress_placeholder.progress(0)
        status_text = status_placeholder.empty()
        
        status_text.text("Processing document...")
        progress_bar.progress(25)
        
        db = drh.create_vector_db_from_documents(documents)
        st.session_state.db = db
        st.session_state.documents = documents
        
        # Store document metadata
        st.session_state.document_metadata[source] = {
            "type": input_method,
            "size": len(documents),
            "chunks": len(documents),
            "timestamp": datetime.now().isoformat()
        }
        
        progress_bar.progress(75)
        status_text.text("Creating knowledge base...")
        
        # Get answer
        if query:
            status_text.text("Searching for answer...")
            progress_bar.progress(90)
            
            response = drh.get_response_from_query(db, query)
            
            # Add to query history
            st.session_state.query_history.append({
                "query": query,
                "response": response,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source
            })
            
            progress_bar.progress(100)
            status_text.text("Complete!")
            
            # Display results inside the left column using the placeholder
            with answer_placeholder.container():
                st.markdown("---")
                st.subheader("🤖 Answer:")
                st.write(response)
                
                # Show source information
                st.subheader("📚 Source Information:")
                col_info1, col_info2, col_info3 = st.columns(3)
                with col_info1:
                    st.metric("Source", source)
                with col_info2:
                    st.metric("Chunks Used", 4)
                with col_info3:
                    st.metric("Total Chunks", len(db.similarity_search(query, k=100)))

            # Persist answer and context so UI doesn't clear on reruns
            st.session_state["last_answer"] = response
            st.session_state["last_source"] = source
            st.session_state["last_query"] = query
        
        # Clear progress indicators (top-left)
        progress_placeholder.empty()
        status_placeholder.empty()
        
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Please check your input and try again.")

# Footer
st.markdown("---")
st.markdown("### 💡 Tips & Features:")
col_tip1, col_tip2, col_tip3 = st.columns(3)

with col_tip1:
    st.markdown("""
    **📄 Document Types:**
    - PDF files: Research papers, reports
    - Text files: .txt, .md files
    - Web URLs: Any web page content
    - Multiple files: Batch processing
    """)

with col_tip2:
    st.markdown("""
    **🔍 Query Features:**
    - Query history
    - Export results
    """)

with col_tip3:
    st.markdown("""
    **⚡ Quick Actions:**
    - Reuse previous queries
    - Clear history
    - Document stats
    - Export data
    """)

# Clean up temporary files
if 'tmp_file_path' in locals():
    try:
        os.unlink(tmp_file_path)
    except:
        pass
