"""

[Top-K 값이 품질에 미치는 영향 실험 코드]

- Top-K가 커질수록 필요한 문맥 포함 비율이 올라가는지
- Top-K가 커질수록 context 길이와 응답 비용이 증가하는지
- Top-K가 너무 커졌을 때 노이즈가 증가할 가능성이 있는지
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

    splits = split_documents_token_based(
        docs,
        chunk_size=512,
        chunk_overlap=100
    )

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = build_chroma(
        splits=splits,
        embedding=embedding,
        persist_directory="./experiments/top_k",
        collection_name="top_k",
        reset=True
    )

    top_k_values = [3, 5, 10]

    rows = []

    for top_k in top_k_values:
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": top_k}
        )

        hit_count = 0
        total_time = 0
        total_context_length = 0

        for item in eval_questions:
            start = time.perf_counter()

            docs = retriever.invoke(item["question"])

            elapsed = time.perf_counter() - start
            total_time += elapsed

            context_text = "\n\n".join(doc.page_content for doc in docs)
            total_context_length += len(context_text)

            is_hit = contains_required_context(
                docs,
                item["must_contain"]
            )

            if is_hit:
                hit_count += 1

        rows.append({
            "top_k": top_k,
            "context_hit_rate": round(hit_count / len(eval_questions), 3),
            "avg_retrieval_time_sec": round(total_time / len(eval_questions), 4),
            "avg_context_length": round(total_context_length / len(eval_questions), 1)
        })

    print_result_table(rows)


if __name__ == "__main__":
    main()