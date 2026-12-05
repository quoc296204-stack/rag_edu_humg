import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Thư mục dữ liệu
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHUNKS_DIR = DATA_DIR / "chunks"

# Danh mục tài liệu tri thức (đưa vào ChromaDB)
SOURCE_CATEGORIES = ["chuan_dau_ra", "chuong_trinh", "quy_che"]
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".xlsx", ".xls"}

# Biểu mẫu Google Drive (xử lý ngoài RAG)
FORMS_JSONL = RAW_DATA_DIR / "drive_links" / "bieu_mau.jsonl"
DRIVE_LINKS_CSV = RAW_DATA_DIR / "drive_links" / "drive_links.csv"
FORM_MATCH_THRESHOLD = float(os.getenv("FORM_MATCH_THRESHOLD", 0.45))

# Vector Store (ChromaDB)
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_edu_collection")

# Cấu hình Google Gemini
GEMINI_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# Tham số Ingestion
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 900))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 180))
MIN_CHUNK_LENGTH = int(os.getenv("MIN_CHUNK_LENGTH", 60))
DEDUP_SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", 0.92))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 40))

# Tham số Hybrid Search + Rerank (Lấy Top 20 -> Rerank giữ Top 4)
CANDIDATE_K = int(os.getenv("CANDIDATE_K", 20))
TOP_K = int(os.getenv("TOP_K", 4))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", 0.5))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", 0.5))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", 4))