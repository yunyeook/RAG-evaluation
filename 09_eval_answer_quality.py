"""

[09_eval_answer_quality.py]
- 검색 결과에 정답 근거가 포함됐는지
- LLM 답변에 기대 키워드가 포함됐는지
- 검색 품질과 답변 품질이 같이 좋은지
"""

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from rag_eval_utils import (
    load_eval_questions,
    run_rag_answer,
    answer_contains_keywords,
    contains_required_context,
    print_result_table
)


def main():
    eval_questions = load_eval_questions()

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    db = Chroma(
        persist_directory="./experiments/top_k",
        embedding_function=embedding,
        collection_name="top_k"
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    rows = []

    for item in eval_questions:
        answer, docs = run_rag_answer(
            retriever,
            item["question"]
        )

        context_hit = contains_required_context(
            docs,
            item["must_contain"]
        )

        keyword_score = answer_contains_keywords(
            answer,
            item["answer_keywords"]
        )

        rows.append({
            "id": item["id"],
            "question": item["question"],
            "context_hit": context_hit,
            "answer_keyword_score": round(keyword_score, 3),
            "answer": answer[:100].replace("\n", " ")
        })

    print_result_table(rows)


if __name__ == "__main__":
    main()