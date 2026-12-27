"""HireFlow - Clean Architecture Implementation"""

import streamlit as st
from pathlib import Path
import sys
from typing import Any

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from core.hybrid_indexer import HybridIndexer
from core.vector_store import VectorStore
from core.re_ranker import ReRanker
from core.ingestion import load_resumes, DocumentProcessor, name_from_filename
from core.parsing import ResumeParser
from core.search_router import SearchRouter
from utils.schemas import JobDescription, Resume
from core.memory_rag import MemoryRAG
from langchain_core.documents import Document

# Data directory
DATA_RESUMES_DIR = project_root / "data" / "resumes"

# Page config
st.set_page_config(page_title="HireFlow", page_icon="🎯", layout="wide")

# ============================================================================
# SYSTEM INITIALIZATION (Clean, minimal)
# ============================================================================

class SystemManager:
    """Manages system components without business logic.

    Built once per server process via get_system_manager() (st.cache_resource),
    so Pinecone is connected and resumes are embedded only once - not on every click.
    """
    
    def __init__(self):
        self._components = {}
        self._initialized = False
        self.messages = []   # Startup messages shown in the sidebar
    
    def initialize(self) -> bool:
        """Initialize core system components"""
        if self._initialized:
            return True
            
        try:
            # Initialize VectorStore (one shared Pinecone connection)
            vector_store = VectorStore()
            vector_store_ready = vector_store.initialize()
            if not vector_store_ready:
                self.messages.append("Pinecone unavailable - running keyword (BM25) search only")
            
            # Create core components (BM25 search works even without Pinecone)
            hybrid_indexer = HybridIndexer(vector_store=vector_store)
            document_processor = DocumentProcessor()
            reranker = ReRanker()
            try:
                resume_parser = ResumeParser()
            except Exception as e:
                resume_parser = None
                self.messages.append(f"Resume parser unavailable: {e}")
            
            # Auto-index existing resumes using core module
            try:
                existing_resumes = load_resumes(str(DATA_RESUMES_DIR))
                if existing_resumes:
                    hybrid_indexer.index_resumes(existing_resumes)
                    self.messages.append(f"Indexed {len(existing_resumes)} existing resumes")
            except Exception as e:
                self.messages.append(f"Auto-indexing failed: {e}")
            
            # Store components
            self._components = {
                'vector_store': vector_store,
                'hybrid_indexer': hybrid_indexer,
                'search_router': SearchRouter(hybrid_indexer=hybrid_indexer),
                'document_processor': document_processor,
                'resume_parser': resume_parser,
                'reranker': reranker,
                'vector_store_ready': vector_store_ready
            }
            
            self._initialized = True
            return True
            
        except Exception as e:
            st.error(f"System initialization failed: {e}")
            return False

    def get_component(self, name: str) -> Any:
        """Get component by name"""
        if not self._initialized:
            raise RuntimeError("System not initialized")
        if name == 'memory_rag':
            # Memory belongs to one browser session, so it lives in session_state
            if 'memory_rag' not in st.session_state:
                st.session_state.memory_rag = MemoryRAG()
            return st.session_state.memory_rag
        return self._components.get(name)
    
    def is_ready(self) -> bool:
        """Check if system is ready (search works with BM25 even without Pinecone)"""
        return self._initialized


@st.cache_resource(show_spinner="Starting HireFlow: connecting to Pinecone and indexing resumes...")
def get_system_manager() -> SystemManager:
    """Create and initialize the SystemManager once; reused across reruns and users"""
    manager = SystemManager()
    manager.initialize()
    return manager

# ============================================================================
# UI LAYER (Only UI logic, no business logic)
# ============================================================================

class HireFlowUI:
    """Clean UI layer that delegates to core modules"""
    
    def __init__(self, system_manager: SystemManager):
        self.system_manager = system_manager
    
    def render_upload_section(self):
        """Render resume upload section"""
        st.header("Add Resumes")
        st.info("Upload PDF resumes to search through")
        
        resume_files = st.file_uploader("Select PDF Resumes", type="pdf", accept_multiple_files=True)
        
        if resume_files:
            st.success(f"Selected {len(resume_files)} resume(s)")
            if st.button("Process & Index Resumes", type="primary"):
                self.handle_resume_upload(resume_files)
    
    def render_search_section(self):
        """Render candidate search section"""
        st.header("Search Candidates")
        st.info("Enter job details to find matching candidates")
        
        with st.form("search_form"):
            job_title = st.text_input("Job Title", placeholder="e.g., Senior Accountant")
            job_description = st.text_area("Job Description", placeholder="e.g., Senior accountant with QuickBooks experience to handle tax preparation and payroll.", height=100)
            required_skills = st.text_area("Required Skills (one per line)", placeholder="QuickBooks\nTax Preparation\nFinancial Reporting")
            top_k = st.slider("Number of Results", 3, 10, 5)
            
            submitted = st.form_submit_button("Find Candidates", type="primary")
        
        if submitted and job_description:
            self.handle_search(job_title, job_description, required_skills, top_k)
    
    def render_status_sidebar(self):
        """Render system status in sidebar"""
        st.sidebar.header("System Status")
        
        if self.system_manager.is_ready():
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')
            if hybrid_indexer:
                st.sidebar.write(f"**Resumes Indexed:** {len(hybrid_indexer.resume_docs)}")
            vector_ready = self.system_manager.get_component('vector_store_ready')
            st.sidebar.write(f"**Search:** {'Hybrid (BM25 + Pinecone)' if vector_ready else 'Keyword only (BM25)'}")
            st.sidebar.write("**System:** Ready")
            for message in self.system_manager.messages:
                st.sidebar.caption(message)
        else:
            st.sidebar.write("**System:** Initializing...")
        
        # Add Memory & Evaluation section
        st.sidebar.markdown("---")
        st.sidebar.write("**Memory & Evaluation:**")
        
        memory_rag = self.system_manager.get_component('memory_rag')
        if memory_rag:
            stats = memory_rag.get_memory_stats()
            st.sidebar.write(f"• Total Interactions: {stats['total_messages']}")
            st.sidebar.write(f"• Searches: {stats['search_count']}")
            st.sidebar.write(f"• Candidate Views: {stats['candidate_views']}")
        
        # Navigation
        st.sidebar.markdown("---")
        st.sidebar.write("**Navigation:**")
        if st.sidebar.button("📊 Memory & Evaluation", width="stretch"):
            st.session_state.page = "memory_eval"
        if st.sidebar.button("🏠 Main Page", width="stretch"):
            st.session_state.page = "main"
    
    def render_memory_evaluation_page(self):
        """Render Memory & Evaluation page"""
        st.header("🧠 Memory & Evaluation Dashboard")
        
        # Memory RAG Section
        st.subheader("📝 Search Memory")
        memory_rag = self.system_manager.get_component('memory_rag')
        
        if memory_rag:
            # Show memory stats
            col1, col2, col3 = st.columns(3)
            stats = memory_rag.get_memory_stats()
            
            with col1:
                st.metric("Total Interactions", stats['total_messages'])
            with col2:
                st.metric("Searches", stats['search_count'])
            with col3:
                st.metric("Candidate Views", stats['candidate_views'])
            
            # Show recent search history
            st.subheader("🔍 Recent Search History")
            search_history = memory_rag.get_search_history()
            if search_history:
                for i, query in enumerate(search_history, 1):
                    st.write(f"{i}. **{query}**")
            else:
                st.info("No search history yet. Perform some searches to see them here!")
            
            # Show recent interactions
            st.subheader("👥 Recent Interactions")
            messages = memory_rag.get_recent_messages(10)  # Last 10 messages
            for msg in messages:
                if hasattr(msg, 'content'):
                    if "Search:" in msg.content:
                        st.write(f"🔍 **{msg.content}**")
                    elif "Viewed candidate:" in msg.content:
                        st.write(f"👀 **{msg.content}**")
                    else:
                        st.write(f"💬 {msg.content}")
        else:
            st.warning("Memory RAG not available")
        
        # RAG Evaluation Section
        st.subheader("📊 RAG Quality Evaluation")
        st.info("Evaluate the quality of your search results using RAGAS metrics")
        
        # Simple evaluation form
        with st.form("evaluation_form"):
            eval_query = st.text_input("Query to Evaluate", placeholder="e.g., Senior Accountant with QuickBooks")
            expected_skills = st.text_area("Expected Skills (one per line)", placeholder="QuickBooks\nAccounting\nExcel")
            eval_top_k = st.slider("Number of Results to Evaluate", 3, 10, 5)
            
            if st.form_submit_button("Evaluate Search Quality"):
                if eval_query and expected_skills:
                    self.run_evaluation(eval_query, expected_skills.split('\n'), eval_top_k)
                else:
                    st.warning("Please provide both query and expected skills")
    
    def run_evaluation(self, query: str, expected_skills: list, top_k: int):
        """Run RAG evaluation"""
        try:
            from core.evaluator import RAGEvaluator
            
            # Evaluate against the SAME indexed resumes the app searches
            evaluator = RAGEvaluator(search_router=self.system_manager.get_component('search_router'))
            st.info("Running evaluation... This may take a moment.")
            
            # Clean up skills list
            skills = [s.strip() for s in expected_skills if s.strip()]
            
            # Run evaluation
            metrics = evaluator.evaluate_search_quality(query, skills, "deep", top_k)
            
            if metrics:
                st.success("Evaluation completed!")
                
                # Display metrics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Answer Relevancy", f"{metrics.answer_relevancy:.2f}")
                    st.metric("Context Precision", f"{metrics.context_precision:.2f}")
                
                with col2:
                    st.metric("Faithfulness", f"{metrics.faithfulness:.2f}")
                    st.metric("Answer Correctness", f"{metrics.answer_correctness:.2f}")
                
                st.metric("Overall Score", f"{metrics.overall_score:.2f}")
                
                # Interpretation (RAGAS scores are between 0 and 1)
                if metrics.overall_score >= 0.8:
                    st.success("Excellent search quality! 🎉")
                elif metrics.overall_score >= 0.6:
                    st.info("Good search quality. Room for improvement.")
                else:
                    st.warning("Search quality needs improvement. Consider refining your query or adding more relevant resumes.")
            else:
                st.warning("Evaluation returned no results. Check your query and available data.")
                
        except Exception as e:
            st.error(f"Evaluation failed: {e}")
            st.info("This might be due to missing dependencies or configuration issues.")
    
    def handle_resume_upload(self, resume_files):
        """Handle resume upload using core modules"""
        try:
            document_processor = self.system_manager.get_component('document_processor')
            resume_parser = self.system_manager.get_component('resume_parser')
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')
            
            if not all([document_processor, hybrid_indexer]):
                st.error("System not ready for resume processing")
                return
            
            st.info(f"Processing {len(resume_files)} resume(s)...")
            
            processed = 0
            for file in resume_files:
                try:
                    # Use core module to process resume
                    import os
                    os.makedirs(DATA_RESUMES_DIR, exist_ok=True)
                    temp_path = str(DATA_RESUMES_DIR / file.name)
                    
                    with open(temp_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    # Use core DocumentProcessor to get text
                    text = document_processor.load_pdf(temp_path)
                    if text:
                        stem = Path(file.name).stem
                        candidate_id = f"c_{stem}"
                        metadata = {
                            'source': temp_path,
                            'filename': file.name,
                            'candidate_id': candidate_id,
                            'name': name_from_filename(file.name)
                        }
                        
                        # Use core ResumeParser (LLM) to extract structured fields
                        if resume_parser:
                            try:
                                parsed = resume_parser.parse_resume(text, candidate_id)
                                # Pinecone metadata cannot hold None, so copy only real values
                                for key in ('name', 'location', 'skills', 'experience'):
                                    if parsed.get(key):
                                        metadata[key] = parsed[key]
                            except Exception as e:
                                st.warning(f"{file.name} - LLM parsing skipped: {e}")
                        
                        resume_doc = Document(page_content=text, metadata=metadata)
                        
                        # append=True adds to the existing index instead of replacing it
                        indexing_result = hybrid_indexer.index_resumes([resume_doc], append=True)
                        
                        if indexing_result:
                            processed += 1
                            st.success(f"{file.name} - Indexed successfully")
                        else:
                            st.warning(f"{file.name} - Indexing failed")
                    else:
                        st.error(f"{file.name} - Could not extract text")
                        
                except Exception as e:
                    st.error(f"Failed to process {file.name}: {e}")
            
            if processed > 0:
                st.success(f"Successfully processed and indexed {processed} resumes!")
                st.rerun()
                
        except Exception as e:
            st.error(f"Resume upload failed: {e}")
    
    def handle_search(self, job_title: str, job_description: str, required_skills: str, top_k: int):
        """Handle candidate search using core modules"""
        try:
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')
            reranker = self.system_manager.get_component('reranker')
            
            if not hybrid_indexer:
                st.error("Search service not available")
                return
            
            with st.spinner("Searching candidates..."):
                # Use core HybridIndexer for search
                skills_list = [s.strip() for s in required_skills.split('\n') if s.strip()] if required_skills else []
                search_query = f"{job_title} {' '.join(skills_list)} {job_description}"
                
                # Core module handles the search logic
                candidates_data = hybrid_indexer.search_resumes(search_query, top_k=top_k)
                
                # Record search (once) in Memory RAG
                memory_rag = self.system_manager.get_component('memory_rag')
                if memory_rag:
                    memory_rag.record_search(job_title or search_query[:80], len(candidates_data))
                
                if candidates_data:
                    st.success(f"Found {len(candidates_data)} candidates!")

                    # Record candidate views in Memory RAG
                    if memory_rag:
                        for candidate in candidates_data[:3]:  # Record top 3 candidates
                            candidate_name = candidate.get('name', 'Unknown Candidate')
                            memory_rag.record_candidate_view(candidate_name)

                    self.display_search_results(candidates_data, job_title or "Position", job_description, reranker, skills_list)
                else:
                    st.warning("No matching candidates found")
                    
        except Exception as e:
            st.error(f"Search failed: {e}")
    
    def display_search_results(self, candidates_data: list, job_title: str, job_description: str, reranker: ReRanker, required_skills: list = None):
        """Display search results from core module data"""
        st.header(f"Top Matches for: {job_title}")
        
        for i, candidate in enumerate(candidates_data):
            with st.expander(f"{candidate.get('name', f'Candidate {i+1}')}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write(f"**Final Score:** {candidate.get('combined_score', 0):.2f}")
                    st.write(f"**Keyword (BM25) Score:** {candidate.get('bm25_score', 0):.2f} | "
                             f"**Semantic (Vector) Score:** {candidate.get('vector_score', 0):.2f}")
                    st.write(f"**Skills:** {', '.join(candidate.get('skills') or []) or 'N/A'}")
                    st.write(f"**Experience:** {candidate.get('experience') or 'N/A'}")
                    st.write(f"**Location:** {candidate.get('location', 'N/A')}")
                    
                    if candidate.get('text'):
                        st.markdown("**Resume Preview:**")
                        text = candidate.get('text', '')
                        st.text(text[:300] + "..." if len(text) > 300 else text)
                    
                    # AI evaluation for top candidates using core ReRanker
                    if i < 3 and reranker:
                        self.display_ai_evaluation(candidate, job_title, job_description, reranker, required_skills)
                
                with col2:
                    # Show only the final score
                    final_score = candidate.get('combined_score', 0)
                    
                    if final_score > 0:
                        st.metric("Final Score", f"{final_score:.2f}")
    
    def display_ai_evaluation(self, candidate: dict, job_title: str, job_description: str, reranker: ReRanker, required_skills: list = None):
        """Display AI evaluation using core ReRanker"""
        try:
            # Create objects for core ReRanker
            jd = JobDescription(
                jd_id=f"jd_{job_title.lower().replace(' ', '_')}",
                title=job_title or "Position",
                text=job_description,
                required_skills=required_skills or []
            )
            
            experience = candidate.get('experience')
            resume = Resume(
                candidate_id=candidate.get('candidate_id', 'unknown'),
                name=candidate.get('name', 'Unknown'),
                experience=experience if isinstance(experience, int) else None,
                skills=candidate.get('skills') or [],
                text=candidate.get('text', '')
            )
            
            # Use core ReRanker for evaluation
            evaluation = reranker.evaluate_candidate(resume, jd)
            if evaluation:
                eval_data = evaluation.model_dump()
                fit_score = eval_data.get('fit_score', 0)
                
                st.markdown("**AI Evaluation:**")
                if fit_score >= 80:
                    st.success(f"**AI Fit Score: {fit_score}/100**")
                elif fit_score >= 60:
                    st.info(f"**AI Fit Score: {fit_score}/100**")
                else:
                    st.warning(f"**AI Fit Score: {fit_score}/100**")
                
                # Show strengths and gaps from core evaluation
                strengths = eval_data.get('strengths', [])
                if strengths:
                    st.write("**Strengths:**")
                    for s in strengths[:2]:
                        st.write(f"• {s}")
                
                gaps = eval_data.get('gaps', [])
                if gaps:
                    st.write("**Gaps:**")
                    for g in gaps[:2]:
                        st.write(f"• {g}")
                
                summary = eval_data.get('summary', '')
                if summary:
                    st.write("**Summary:**")
                    st.write(summary)
                    
        except Exception as e:
            st.info(f"AI evaluation not available: {e}")

# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

def main():
    st.title("HireFlow - AI Resume Search")

    # Initialize session state for page navigation
    if 'page' not in st.session_state:
        st.session_state.page = 'main'

    # Initialize system manager (cached: built once, not on every rerun)
    system_manager = get_system_manager()
    if not system_manager.is_ready():
        st.error("System initialization failed. Please check configuration.")
        return

    # Create UI with dependency injection
    ui = HireFlowUI(system_manager)

    # Render status sidebar (always visible)
    ui.render_status_sidebar()

    # Render page based on navigation state
    if st.session_state.get('page') == 'memory_eval':
        ui.render_memory_evaluation_page()
    else:
        # Render main page UI components
        col1, col2 = st.columns([1, 1])

        with col1:
            ui.render_upload_section()

        with col2:
            ui.render_search_section()

if __name__ == "__main__":
    main()
