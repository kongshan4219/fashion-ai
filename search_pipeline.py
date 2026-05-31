#!/usr/bin/env python3
"""Fashion-AI 方案B+ 检索流水线

两阶段架构的 Phase 1：Embedding + Milvus 混合检索。
输出 JSON 给 Agent（Phase 2）消费，Agent 用 vision_analyze + MCP Codex 完成
风格分析和生图。

用法:
    python search_pipeline.py setup                     # 首次：建库+入库
    python search_pipeline.py search --new-id NEW001    # 单新品检索
    python search_pipeline.py search --all              # 全部新品检索
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import config
from data_setup import create_sample_products_csv, create_sample_new_products_csv
from embeddings import get_image_embeddings, build_tfidf, sparse_to_dict
from milvus_store import get_client, create_collection, insert_products, hybrid_search
from utils import load_image


# ═══════════════════════════════════════════════════════════════════════════
# setup 子命令
# ═══════════════════════════════════════════════════════════════════════════

def cmd_setup(args):
    """初始化数据 → 生成 Embedding → 建 Milvus 库 → 入库"""
    # 1. 确保示例数据存在
    if not os.path.exists(config.PRODUCT_CSV):
        create_sample_products_csv()
    if not os.path.exists(config.NEW_PRODUCT_CSV):
        create_sample_new_products_csv()

    # 2. 加载历史商品
    with open(config.PRODUCT_CSV, newline="", encoding="utf-8") as f:
        products = list(csv.DictReader(f))
    print(f"Loaded {len(products)} products from {config.PRODUCT_CSV}")

    product_images = []
    for p in products:
        img = load_image(os.path.join(config.IMAGE_DIR, p["image_path"]))
        product_images.append(img)

    # 3. Dense Embedding（OpenRouter，免费模型）
    print("\n[1/3] Generating dense image embeddings (OpenRouter, free)...")
    if not config.OPENROUTER_API_KEY or config.OPENROUTER_API_KEY.startswith("your_"):
        print("  ERROR: OPENROUTER_API_KEY not set in .env file.")
        print("  Embedding model is free but requires an API key for auth.")
        print("  Get one at https://openrouter.ai/keys")
        sys.exit(1)
    dense_vectors = get_image_embeddings(product_images)
    print(f"  Dense vectors: {dense_vectors.shape}  (products × {config.EMBED_DIM}d)")

    # 4. Sparse Embedding（TF-IDF，本地）
    print("\n[2/3] Building TF-IDF sparse vectors (local)...")
    descriptions = [p["description"] for p in products]
    tfidf, sparse_vectors = build_tfidf(descriptions)
    print(f"  Sparse vectors: {len(sparse_vectors)} products, vocab size: {len(tfidf.vocabulary_)}")

    # 5. 建 Milvus 库 + 入库
    print("\n[3/3] Creating Milvus Lite collection and inserting data...")
    client = get_client()
    create_collection(client)
    insert_products(client, products, dense_vectors, sparse_vectors)

    print(f"\nSetup complete! Milvus DB at: {config.MILVUS_URI}")
    print(f"  Next: python search_pipeline.py search --new-id NEW001")


# ═══════════════════════════════════════════════════════════════════════════
# search 子命令
# ═══════════════════════════════════════════════════════════════════════════

def cmd_search(args):
    """混合检索 → 输出 JSON 给 Agent"""
    client = get_client()

    if not client.has_collection(config.COLLECTION_NAME):
        print("ERROR: Collection not found. Run setup first:")
        print("  python search_pipeline.py setup")
        sys.exit(1)

    # Milvus Lite 需要显式 load 才能查询
    client.load_collection(config.COLLECTION_NAME)

    # 加载数据
    with open(config.NEW_PRODUCT_CSV, newline="", encoding="utf-8") as f:
        new_products_all = list(csv.DictReader(f))
    with open(config.PRODUCT_CSV, newline="", encoding="utf-8") as f:
        products = list(csv.DictReader(f))

    descriptions = [p["description"] for p in products]
    tfidf, _ = build_tfidf(descriptions)

    # 过滤目标新品
    if args.new_id:
        new_products_all = [p for p in new_products_all if p["new_id"] == args.new_id]
        if not new_products_all:
            print(f"ERROR: New product '{args.new_id}' not found in {config.NEW_PRODUCT_CSV}")
            sys.exit(1)

    top_k = args.top_k
    threshold = args.sales_threshold
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    for new_prod in new_products_all:
        nid = new_prod["new_id"]
        print(f"\n{'='*60}")
        print(f"Searching: {nid} ({new_prod['category']}, {new_prod['style']}, {new_prod['season']})")
        print(f"{'='*60}")

        # Resolve templates
        category = new_prod['category']
        if args.templates:
            templates = [t.strip() for t in args.templates.split(",")]
        else:
            templates = config.CATEGORY_TEMPLATES.get(
                category, config.CATEGORY_TEMPLATES["*"]
            )
        print(f"  Templates: {templates}")

        # 加载新品图
        new_img_path = os.path.join(config.NEW_PRODUCT_DIR, new_prod["image_path"])
        new_img = load_image(new_img_path)

        # 编码查询
        query_dense = get_image_embeddings([new_img], batch_size=1)[0]
        query_text = f"{new_prod['category']} {new_prod['style']} {new_prod['season']} {new_prod.get('prompt_hint', '')}"
        query_sparse = sparse_to_dict(tfidf.transform([query_text])[0])
        filter_expr = f'category == "{new_prod["category"]}" and sales_count > {threshold}'

        print(f"  Filter: {filter_expr}")

        # 混合检索
        results = hybrid_search(client, query_dense.tolist(), query_sparse, filter_expr, top_k)

        if not results:
            print(f"  ⚠ No similar bestsellers found for {nid}")
            continue

        # 构建输出
        bestsellers = []
        for hit in results:
            entity = hit["entity"]
            bestsellers.append({
                "product_id": entity["product_id"],
                "image_path": f"{entity['product_id']}.jpg",
                "category": entity["category"],
                "style": entity.get("style", ""),
                "color": entity.get("color", ""),
                "season": entity.get("season", ""),
                "sales_count": entity.get("sales_count", 0),
                "description": entity.get("description", ""),
                "price": entity.get("price", 0),
                "score": round(hit["distance"], 4),
            })
            print(f"  ✅ {entity['product_id']} | {entity.get('color','')} {entity.get('style','')} "
                  f"| sales: {entity.get('sales_count',0)} | score: {hit['distance']:.4f}")

        output = {
            "new_id": nid,
            "new_image_path": os.path.join("new_products", new_prod["image_path"]),
            "category": new_prod["category"],
            "style": new_prod["style"],
            "season": new_prod["season"],
            "prompt_hint": new_prod.get("prompt_hint", ""),
            "templates": templates,
            "bestsellers": bestsellers,
        }

        # 输出 JSON
        json_path = os.path.join(config.OUTPUT_DIR, f"search_{nid}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"  📄 Output: {json_path}")

    print(f"\nDone. Agent can now read JSON files from {config.OUTPUT_DIR}/")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Fashion-AI B+ Search Pipeline — Phase 1: retrieval → JSON"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Init data, build embeddings, create Milvus index")
    p_setup.set_defaults(func=cmd_setup)

    p_search = sub.add_parser("search", help="Hybrid search for similar bestsellers → JSON")
    p_search.add_argument("--new-id", default=None, help="Specific new product ID, e.g. NEW001")
    p_search.add_argument("--templates", default=None,
                        help="Comma-separated template IDs (e.g. main_white,main_scene). Overrides category defaults.")
    p_search.add_argument("--all", action="store_true", help="Search all new products")
    p_search.add_argument("--top-k", type=int, default=config.TOP_K)
    p_search.add_argument("--sales-threshold", type=int, default=config.SALES_THRESHOLD)
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
