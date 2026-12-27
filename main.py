"""
HireFlow - Comprehensive AI-Powered Candidate Search Engine
===========================================================

This is the main entry point for testing and demonstrating all HireFlow capabilities:
- Complete document processing pipeline (PDF → Text → Embeddings → Index)
- Multiple search modes (Vector, Hybrid BM25+Vector, AI-Enhanced)
- AI-powered evaluation and re-ranking with Gemini LLM
- Memory system for conversation tracking
- Quality evaluation with RAGAS metrics
- System health monitoring and diagnostics

Usage: python main.py
"""

import os
import sys
from typing import Dict, List
from core.ingestion import load_resumes, load_job_descriptions
from core.vector_store import VectorStore
from core.hybrid_indexer import HybridIndexer
from core.search_router import SearchRouter
from core.parsing import ResumeParser, JobParser
from core.re_ranker import ReRanker
from core.evaluator import RAGEvaluator
from core.memory_rag import MemoryRAG
from utils.config import GOOGLE_API_KEY, PINECONE_API_KEY
from utils.utils import get_logger, load_pdf
from utils.schemas import JobDescription, Resume

logger = get_logger(__name__)

class HireFlowDemo:

    def __init__(self):
        self.components = {
            'vector_store': None,
            'hybrid_indexer': None,
            'search_router': None,
            'reranker': None,
            'evaluator': None,
            'memory': None,
            'resume_parser': None,
            'job_parser': None
        }
        self.system_ready = False

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.resume_dir = os.path.join(base_dir, "data", "resumes")
        self.jd_dir = os.path.join(base_dir, "data", "jd")

    def show_banner(self):
        print("\n" + "="*100)
        print("HireFlow: AI-powered Candidate Search Engine")
        print("Complete System Demonstration & Testing Platform")
        print("="*100)

    def check_prerequisites(self) -> bool:
        print("\nChecking pre-requisites . . .")

        # check API keys
        if not GOOGLE_API_KEY:
            print("ERROR: GOOGLE_API_KEY is not set in environment.")
            return False
        print("OK: GOOGLE_API_KEY key configured.")

        if not PINECONE_API_KEY:
            print("ERROR: PINECONE_API_KEY is not set in environment.")
            return False
        print("OK: PINECONE_API_KEY key configured.")

        # check data directories
        if not os.path.exists(self.resume_dir):
            print(f"ERROR: Resume directory not found: `{self.resume_dir}`")
            return False
        if not os.path.exists(self.jd_dir):
            print(f"ERROR: Job Description directory not found: `{self.jd_dir}`")
            return False

        resume_count = len([f for f in os.listdir(self.resume_dir) if f.endswith('.pdf')])
        jd_count = len([f for f in os.listdir(self.jd_dir) if f.endswith('.pdf')])

        print(f"OK: Found {resume_count} resumes and {jd_count} job descriptions")

        if resume_count == 0 or jd_count == 0:
            print("ERROR: No PDF files found in the data directories")
            return False

        return True

    def initialize_system(self) -> bool:
        print("\nInitializing HireFlow System . . .")

        try:
            # initialize vector store
            print("Initializing Vector Store (Pinecone) . . .")
            self.components['vector_store'] = VectorStore()
            if not self.components['vector_store'].initialize():
                print("ERROR: Vector Store initialization failed.")
                return False
            print("OK: Vector Store is ready.")

            # initialize hybrid indexer
            print("Initializing Hybrid Indexer (BM25 + Vector) . . .")
            self.components['hybrid_indexer'] = HybridIndexer(vector_store=self.components['vector_store'])
            print("OK: Hybrid Indexer is ready.")

            # initialize Search Router
            print("Initializing Search Router . . .")
            self.components['search_router'] = SearchRouter(hybrid_indexer=self.components['hybrid_indexer'])
            print("OK: Search Router is ready.")

            # initialize AI Components 
            print("Initializing AI Components . . . ")
            self.components['reranker'] = ReRanker()
            self.components['resume_parser'] = ResumeParser()
            self.components['job_parser'] = JobParser()
            print("OK: AI Components is ready.")

            # initialize 
            print("Initializing Evaluation and Memory")
            self.components['evaluator'] = RAGEvaluator(search_router=self.components['search_router'])
            self.components['memory'] = MemoryRAG()
            print("OK: Evaluation and Memory is ready.")

            # system status
            self.system_ready = True
            print("\nHireFlow System successfully initialized!")
            return True

        except Exception as e:
            print(f"ERROR: System Initialization failed: {e}")
            return False

    def load_and_index_documents(self) -> bool:
        """Load and index all documents"""
        print("\nLoading and Indexing documents . . .")

        try:
            # load documents
            print("Loading resumes . . .")
            resumes = load_resumes(self.resume_dir)
            print(f"OK: Loaded {len(resumes)} resumes")

            print("Loading job descriptions . . .")
            jds = load_job_descriptions(self.jd_dir)
            print(f"OK: Loaded {len(jds)} job descriptions")

            # index in hybrid indexer
            print("Indexing resumes (BM25 + Pinecone) . . .")
            if not self.components['hybrid_indexer'].index_resumes(resumes):
                print("ERROR: Resume indexing failed")
                return False
            print("OK: Resumes indexed in the hybrid indexer")

            print("Indexing job descriptions (BM25 + Pinecone) . . .")
            if not self.components['hybrid_indexer'].index_job_descriptions(jds):
                print("ERROR: job descriptions indexing failed")
                return False
            print("OK: Job descriptions indexed in the hybrid indexer")

            return True

        except Exception as e:
            print(f"ERROR: Document loading failed: {e}")
            return False

    def test_search_modes(self):
        print("\nSearch Mode Demo")
        print("-"*70)

        jd_files = [f for f in os.listdir(self.jd_dir) if f.endswith('.pdf')]
        if not jd_files:
            print("ERROR: No job description available for demo")

        sample_jd_path = os.path.join(self.jd_dir, jd_files[0])
        sample_jd_text = load_pdf(sample_jd_path)
        if not sample_jd_text:
            print("ERROR: Could not load sample job description")
            return

        # vector search
        print("\n1. Vector Search (semantic only)")
        vector_results = self.components['vector_store'].search_resumes(search_query, top_k=3)
        print(f"Found {len(vector_results)} candidates")
        self.display_results(vector_results, max_show=2)

        # hybrid search
        print("\n2. Hybrid Search (BM25 + Semantic)")
        hybrid_results = self.components['hybrid_indexer'].search_resumes(search_query, top_k=3)
        print(f"Found {len(hybrid_results)} candidates")
        self.display_results(hybrid_results, max_show=2)

        # AI-Enhanced search
        print("\n3. AI-Enhanced Search (router + re-ranking)")
        router_results = self.components['search_router'].search(search_query, top_k=3, search_mode="deep")
        candidates = router_results.get('results', [])
        print(f"Found {len(candidates)} candidates")
        self.display_results(candidates, max_show=2)

        # record in memory
        self.components['memory'].record_search(search_query, len(candidates))

    def test_ai_evaluation(self):
        print("\nAI Evaluation Demo")
        print("-"*70)

        jd_files = [f for f in os.listdir(self.jd_dir) if f.endswith('.pdf')]
        if not jd_files:
            print("ERROR: No job descriptions available for eval demo")
            return

        sample_jd_path = os.path.join(self.jd_dir, jd_files[0])
        sample_jd_text = load_pdf(sample_jd_path)
        if not sample_jd_text:
            print("ERROR: Could not load sample job description")
            return

        search_query = "senior accountant"
        results = self.components['search_router'].search(search_query, top_k=3, search_mode="deep")
        candidates = results.get('results', [])
        if not candidates:
            print("ERROR: No candidates found for eval demo")
            return

        candidate = candidates[0]
        print(f"Evaluating candidates: {candidate.get('name', 'Unknown')}")

        try:
            parsed_jd = self.components['job_parser'].parse_job_descriptions(sample_jd_text, "demo_jd")
            jd_obj = JobDescription(**parsed_jd)

            resume_obj = Resume(
                candidate_id=candidate.get('candidate_id', 'Unknown'),
                name=candidate.get('name', 'Unknown'),
                text=candidate.get('text')
            )

            evaluation = self.components['reranker'].evaluate_candidate(resume_obj, jd_obj)

            print("\nAI Evaluation Results:")
            print(f" Fit Score: {evaluation.fit_score} / 100")
            print(f" Strengths: {', '.join(evaluation.strengths[:3])}")
            print(f" Gaps: {', '.join(evaluation.gaps[:3])}")
            print(f" Summary: {evaluation.summary[:100]}...")

        except Exception as e:
            print(f"ERROR: AI Eval Demo Failed: {e}")

    def test_quality_metrics(self):
        print("\nSearch Quality Evaluation (RAGAS)")
        print("-"*70)

        try:
            test_query = "senior accountant with CPA"
            expected_skills = ["accounting", "CPA", "financial reporting", "Excel"]

            print(f"Evaluating Query: {test_query}")
            print(f"Expected Skills: {', '.join(expected_skills)}")

            metrics = self.components['evaluator'].evaluate_search_quality(
                test_query, expected_skills, search_mode="deep", top_k=5
            )

            print(f"\nRAGAS Quality Eval Metrics")
            print(f"    Answer Relevancy: {metrics.answer_relevancy:.2f}")
            print(f"    Context Precision: {metrics.context_precision:.2f}")
            print(f"    Faithfulness: {metrics.faithfulness:.2f}")
            print(f"    Answer Correctness: {metrics.answer_correctness:.2f}")
            print(f"    Overall Score: {metrics.overall_score:.2f}")

            if metrics.overall_score >= 0.8:
                print(f"    RESULT: Excellent search quality!")
            elif metrics.overall_score >= 0.6:
                print(f"    RESULT: Good search quality!")
            else:
                print(f"    RESULT: Poor search quality!")

        except Exception as e:
            print(f"ERROR: Quality evaluation failed: {e}")

    def test_memory_system(self):
        print("\nMemory System Demo")
        print("-"*70)

        stats = self.components['memory'].get_memory_stats()
        print(f"Memory Statistics:")
        print(f"    Total Messages: {stats['total_messages']}")
        print(f"    Search Queries: {stats['saerch_count']}")
        print(f"    Candidate View: {stats['candidate_views']}")

        recent_searches = self.components['memory'].get_search_history()
        if recent_searches:
            print("\nRecent Searches:")
            for i, query in enumerate(recent_searches[-3:], 1):
                print(f"    {i}. {query}")
        else:
            print("\nNo search history yet")

    def check_system_status(self):
        print("\nSystem Diagnostics")
        print("-"*70)

        # vector store stats
        if self.components['vector_store']:
            vs_stats = self.components['vector_store'].get_stats()
            print(f"Vector Store Status: {vs_stats.get('status', 'Unknown')}")
            if vs_stats.get('status') == "ready":
                print(f"    Total Vectors: {vs_stats.get('total_vector_count', 0)}")
                print(f"    Dimensions: {vs_stats.get('dimension', 0)}")

        # hybrid indexer stats
        if self.components['hybrid_indexer']:
            hybrid_stats = self.components['hybrid_indexer'].get_index_stats()
            print(f"Hybrid Indexer Status:")
            print(f"Resumes Indexed: {len(self.components['hybrid_indexer'].resume_texts)}")
            print(f"JDs Indexed: {len(self.components['hybrid_indexer'].jd_texts)}")
            print(f"Resumes Ready: {hybrid_stats.get('resumes_ready', False)}")
            print(f"JDs Ready: {hybrid_stats.get('jds_ready', False)}")
            print(f"Vector Ready: {hybrid_stats.get('vector_store_ready', False)}")
            print(f"Hybrid Ready: {hybrid_stats.get('hybrid_ready', False)}")

    def display_results(self, results: List[Dict], max_show: int = 3):
        for i, result in enumerate(results[:max_show], 1):
            metadata = results.get('metadata', {})
            name = results.get('name') or metadata.get('name', f'Candidate {i}')
            score = results.get('score', result.get('combined_score', 0))
            skills = results.get('skills') or []
            experience = results.get('experience') or 'N/A'

            print(f"    {i}. {name}")
            print(f"    Score: {score:.3f} | Experience: {experience} | Skills: {', '.join(skills[:3])}")

    def interactive_menu(self):
        """Interactive menu for exploring HireFlow features"""
        print("\nInteractive HireFlow Explorer")
        print("=" * 50)
        
        while True:
            print("\nAvailable Demonstrations:")
            print("1. Search Mode Comparison")
            print("2. AI Evaluation Demo")
            print("3. Quality Evaluation (RAGAS)")
            print("4. Memory System")
            print("5. System Diagnostics")
            print("6. Reload & Re-index Documents")
            print("7. Exit")
            
            try:
                choice = input("\nSelect option (1-7): ").strip()
                
                if choice == "1":
                    self.test_search_modes()
                elif choice == "2":
                    self.test_ai_evaluation()
                elif choice == "3":
                    self.test_quality_metrics()
                elif choice == "4":
                    self.test_memory_system()
                elif choice == "5":
                    self.check_system_status()
                elif choice == "6":
                    if self.load_and_index_documents():
                        print("OK: Documents reloaded successfully")
                    else:
                        print("ERROR: Document reload failed")
                elif choice == "7":
                    print("\nThank you for exploring HireFlow!")
                    break
                else:
                    print("ERROR: Invalid choice. Please select 1-7.")
                    
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"ERROR: {e}")


def main():
    demo = HireFlowDemo()

    try:
        # print header
        demo.show_banner()

        # check pre-requisites
        if not demo.check_prerequisites():
            print("\nERROR: Prerequisites not met. Please check configuration and data files.")
            return 1

        # Initialize system
        if not demo.initialize_system():
            print("\nERROR: System Initialization failed.")
            return 1

        # load and index documents
        if not demo.load_and_index_documents():
            print("\nERROR: Document loading failed.")
            return 1

        print("\nHireFlow AI is ready for comprehensive testing")

        # run auto demos
        print("\nRunning Automatic Demonstrations...")
        demo.test_search_modes()
        demo.test_ai_evaluation()
        demo.test_memory_system()
        demo.check_system_status()

        demo.interactive_menu()

        return 0

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        return 0
    except Exception as e:
        logger.error(f"Fatal error in main: {e}")
        print(f"\nERROR: Fatal error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
