"""

[Similarity Threshold 적용 코드]

- Chroma의 similarity_search_with_score에서 score는 보통 distance 계열로 해석되는 경우가 많다.
- 즉, 값이 낮을수록 더 유사한 결과일 수 있다.
- 그래서 threshold는 실제 출력 score를 확인한 뒤 조정해야 한다.

"""

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


def main():
    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    db = Chroma(
        persist_directory="./experiments/top_k",
        embedding_function=embedding,
        collection_name="top_k"
    )

    while True:
        question = input("질문: ")

        if question.lower() in ["exit", "quit", "q"]:
            break

        results = db.similarity_search_with_score(
            question,
            k=5
        )

        print("\n검색 결과:")

        for i, (doc, score) in enumerate(results, start=1):
            print(f"\n순위: {i}")
            print(f"score: {score}")
            print(f"source: {doc.metadata.get('source')}")
            print(f"page: {doc.metadata.get('page')}")
            print(doc.page_content[:300])

        threshold = 0.5

        filtered_docs = [
            doc for doc, score in results
            if score <= threshold
        ]

        print("\nThreshold 적용 결과:")
        print(f"기준 threshold: {threshold}")
        print(f"통과 문서 수: {len(filtered_docs)}")

        if not filtered_docs:
            print("관련 근거를 찾을 수 없습니다.")


if __name__ == "__main__":
    main()