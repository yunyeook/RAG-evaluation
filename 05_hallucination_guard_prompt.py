"""

[환각 방지 Prompt 적용 코드]

- 문서에 근거가 없을 때 답변을 제한하는지
- 출처 정보를 함께 보여줄 수 있는지
- temperature=0으로 답변 변동성을 줄일 수 있는지

"""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from rag_eval_utils import format_docs


def main():
    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    db = Chroma(
        persist_directory="./experiments/top_k",
        embedding_function=embedding,
        collection_name="top_k"
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
당신은 문서 기반 질의응답 AI입니다.

반드시 아래 규칙을 지키세요.

규칙:
1. 답변은 반드시 제공된 문서 내용만 근거로 작성하세요.
2. 문서에 없는 내용은 추측하지 마세요.
3. 문서에서 근거를 찾을 수 없으면 "문서에서 근거를 찾을 수 없습니다."라고 답변하세요.
4. 답변 마지막에 참고한 문서의 source와 page를 표시하세요.
5. 마크다운 문법은 사용하지 마세요.

문서:
{context}

질문:
{question}
"""
    )

    chain = prompt | llm

    while True:
        question = input("질문: ")

        if question.lower() in ["exit", "quit", "q"]:
            break

        docs = retriever.invoke(question)
        context = format_docs(docs)

        result = chain.invoke({
            "context": context,
            "question": question
        })

        print("\n답변:")
        print(result.content)

        print("\n검색된 문서 메타데이터:")
        for i, doc in enumerate(docs, start=1):
            print(f"{i}. source={doc.metadata.get('source')}, page={doc.metadata.get('page')}")


if __name__ == "__main__":
    main()