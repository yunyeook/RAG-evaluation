"""
[OpenAI Embedding과 BGE-M3 비교 코드]

- BGE-M3까지 비교하려면 추가로 설치 : pip install langchain-huggingface sentence-transformers 
- OpenAI Embedding과 BGE-M3의 검색 정확도 차이
- 임베딩 생성 시간 차이
- 평균 검색 시간 차이

[주의사항]
- BGE-M3는 처음 실행할 때 모델 다운로드 시간이 걸릴 수 있음
- CPU 환경에서는 느릴 수 있음
"""

import time

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from rag_eval_utils import (
    load_pdf,
    load_eval_questions,
    split_documents_token_based,
    build_chroma,
    contains_required_context,
    print_result_table
)


def evaluate_embedding_model(model_name, embedding, persist_directory):
    docs = load_pdf()
    eval_questions = load_eval_questions()

    splits = split_documents_token_based(
        docs,
        chunk_size=512,
        chunk_overlap=100
    )

    build_start = time.perf_counter()

    vectorstore = build_chroma(
        splits=splits,
        embedding=embedding,
        persist_directory=persist_directory,
        collection_name=model_name.replace("/", "_").replace("-", "_"),
        reset=True
    )

    build_time = time.perf_counter() - build_start

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    hit_count = 0
    total_retrieval_time = 0

    for item in eval_questions:
        start = time.perf_counter()

        docs = retriever.invoke(item["question"])

        elapsed = time.perf_counter() - start
        total_retrieval_time += elapsed

        is_hit = contains_required_context(
            docs,
            item["must_contain"]
        )

        if is_hit:
            hit_count += 1

    return {
        "embedding_model": model_name,
        "context_hit_rate": round(hit_count / len(eval_questions), 3),
        "build_time_sec": round(build_time, 3),
        "avg_retrieval_time_sec": round(total_retrieval_time / len(eval_questions), 4)
    }


def main():
    rows = []

    openai_embedding = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    rows.append(
        evaluate_embedding_model(
            model_name="text-embedding-3-small",
            embedding=openai_embedding,
            persist_directory="./experiments/embed_openai_small"
        )
    )

    bge_m3_embedding = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    rows.append(
        evaluate_embedding_model(
            model_name="BAAI/bge-m3",
            embedding=bge_m3_embedding,
            persist_directory="./experiments/embed_bge_m3"
        )
    )

    print_result_table(rows)


if __name__ == "__main__":
    main()