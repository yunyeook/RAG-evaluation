"""

[Similarity Search와 MMR 비교 코드]

- Similarity Search와 MMR 중 어떤 방식이 정답 근거 문맥을 더 잘 가져오는지
- 검색 시간 차이가 있는지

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


def evaluate_retriever(name, retriever, eval_questions):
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
        persist_directory="./experiments/similarity_mmr",
        collection_name="similarity_mmr",
        reset=True
    )

    similarity_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    mmr_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 20,
            "lambda_mult": 0.5
        }
    )

    rows = []

    rows.append(
        evaluate_retriever(
            "similarity",
            similarity_retriever,
            eval_questions
        )
    )

    rows.append(
        evaluate_retriever(
            "mmr",
            mmr_retriever,
            eval_questions
        )
    )

    print_result_table(rows)


if __name__ == "__main__":
    main()