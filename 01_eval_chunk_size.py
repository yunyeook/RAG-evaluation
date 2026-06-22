"""

[Chunk 사이즈가 검색 품질에 미치는 영향 실험 코드]

- Chunk size별로 필요한 문맥이 Top-K 검색 결과 안에 포함되는 비율
- Chunk size별 평균 검색 시간
- Chunk size별 생성된 chunk 개수

"""


import time
from langchain_openai import OpenAIEmbeddings

from rag_eval_utils import (
    load_pdf,
    load_eval_questions,
    split_documents_token_based,
    build_chroma,
    contains_required_context,
    print_result_table
)


def main():
    docs = load_pdf()
    eval_questions = load_eval_questions()

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    chunk_sizes = [256, 512, 1024]
    top_k = 3

    rows = []

    for chunk_size in chunk_sizes:
        chunk_overlap = int(chunk_size * 0.2)

        splits = split_documents_token_based(
            docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        vectorstore = build_chroma(
            splits=splits,
            embedding=embedding,
            persist_directory=f"./experiments/chunk_{chunk_size}",
            collection_name=f"chunk_{chunk_size}",
            reset=True
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": top_k}
        )

        hit_count = 0
        total_time = 0

        for item in eval_questions:
            start = time.perf_counter()

            retrieved_docs = retriever.invoke(item["question"])

            elapsed = time.perf_counter() - start
            total_time += elapsed

            is_hit = contains_required_context(
                retrieved_docs,
                item["must_contain"]
            )

            if is_hit:
                hit_count += 1

        context_hit_rate = hit_count / len(eval_questions)

        rows.append({
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "split_count": len(splits),
            "context_hit_rate": round(context_hit_rate, 3),
            "avg_retrieval_time_sec": round(total_time / len(eval_questions), 4)
        })

    print_result_table(rows)


if __name__ == "__main__":
    main()