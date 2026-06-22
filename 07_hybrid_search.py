"""
[Hybrid Search 실험 코드]

- Vector 검색만 썼을 때
- BM25 키워드 검색만 썼을 때
- Hybrid Search를 썼을 때
- 각각 필요한 문맥을 얼마나 잘 찾는지
"""

import time

from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from rag_eval_utils import (
    load_pdf,
    load_eval_questions,
    split_documents_token_based,
    build_chroma,
    contains_required_context,
    print_result_table
)


def evaluate(name, retriever, eval_questions):
    hit_count = 0
    total_time = 0

    for item in eval_questions:
        start = time.perf_counter()

        docs = retriever.invoke(item["question"])

        elapsed = time.perf_counter() - start
        total_time += elapsed

        is_hit = contains_required_context(
            docs,
            item["must_contain"]
        )

        if is_hit:
            hit_count += 1

    return {
        "retriever": name,
        "context_hit_rate": round(hit_count / len(eval_questions), 3),
        "avg_retrieval_time_sec": round(total_time / len(eval_questions), 4)
    }


def main():
    docs = load_pdf()
    eval_questions = load_eval_questions()

    splits = split_documents_token_based(
        docs,
        chunk_size=512,
        chunk_overlap=100
    )

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = build_chroma(
        splits=splits,
        embedding=embedding,
        persist_directory="./experiments/hybrid",
        collection_name="hybrid",
        reset=True
    )

    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    bm25_retriever = BM25Retriever.from_documents(splits)
    bm25_retriever.k = 3

    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],
        weights=[
            0.5,
            0.5
        ]
    )

    rows = []

    rows.append(
        evaluate(
            "vector_only",
            vector_retriever,
            eval_questions
        )
    )

    rows.append(
        evaluate(
            "bm25_only",
            bm25_retriever,
            eval_questions
        )
    )

    rows.append(
        evaluate(
            "hybrid_bm25_vector",
            hybrid_retriever,
            eval_questions
        )
    )

    print_result_table(rows)


if __name__ == "__main__":
    main()