"""Fashion-AI 方案B+ 配置 —— 仅 Embedding + Milvus，生图/分析由 Agent 工具完成"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录（无论从哪里运行 Python 脚本，都定位到本项目根）
PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env")

# ── OpenRouter Embedding（仅此一项用外部 API，免费模型）────────────
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"  # free, image+text → 2048d
EMBED_DIM = 2048
EMBED_BATCH_SIZE = 5

# ── Milvus Lite（本地文件，零部署）─────────────────────────────────
MILVUS_URI = str(PROJECT_ROOT / "milvus_fashion.db")
MILVUS_TOKEN = ""
COLLECTION_NAME = "fashion_products"

# ── 检索参数 ──────────────────────────────────────────────────────
TOP_K = 3
SALES_THRESHOLD = 1500

# ── 路径（全部相对于项目根目录）───────────────────────────────────
IMAGE_DIR = str(PROJECT_ROOT / "images")
NEW_PRODUCT_DIR = str(PROJECT_ROOT / "new_products")
PRODUCT_CSV = str(PROJECT_ROOT / "products.csv")
NEW_PRODUCT_CSV = str(PROJECT_ROOT / "new_products.csv")
OUTPUT_DIR = str(PROJECT_ROOT / "output")

# ── 模板系统 ──────────────────────────────────────────────────────
TEMPLATE_DIR = str(PROJECT_ROOT / "templates")

# 品类 → 默认模板列表（"*" 为全局默认，可覆盖）
CATEGORY_TEMPLATES = {
    "*": ["main_white", "main_scene", "detail_banner"],
    "bag_charm":  ["main_white", "main_scene", "sku_variants", "detail_banner"],
    "plush_charm": ["main_white", "main_scene", "sku_variants", "detail_banner"],
    "hair_clip":   ["main_white", "main_scene", "sku_variants", "detail_banner"],
    "hair_bow":    ["main_white", "main_scene", "sku_variants", "detail_banner"],
}


# ── 生图参数（传给 Agent MCP 工具使用）───────────────────────────
ASPECT_RATIO = "3:4"
IMAGE_SIZE = "2K"
