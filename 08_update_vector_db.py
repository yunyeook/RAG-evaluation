"""

[Vector DB 데이터 갱신 코드]
- 문서가 수정되면 어떻게 반영하나요?
- 기존 벡터를 지우고 새 문서를 다시 임베딩해서 저장합니다.
  
"""

import uuid

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from rag_eval_utils import (
    load_pdf,
    split_documents_token_based
)


def main():
    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    collection_name = "update_test"

    vectorstore = Chroma(
        persist_directory="./experiments/update_test",
        embedding_function=embedding,
        collection_name=collection_name
    )

    source_name = "data/ai_policy.pdf"

    existing = vectorstore.get(
        where={"source": source_name}
    )

    existing_ids = existing.get("ids", [])

    if existing_ids:
        vectorstore.delete(ids=existing_ids)
        print(f"기존 문서 삭제 완료: {len(existing_ids)}개")

    docs = load_pdf(source_name)

    splits = split_documents_token_based(
        docs,
        chunk_size=512,
        chunk_overlap=100
    )

    ids = [str(uuid.uuid4()) for _ in splits]

    vectorstore.add_documents(
        documents=splits,
        ids=ids
    )

    print(f"새 문서 저장 완료: {len(splits)}개")


if __name__ == "__main__":
    main()