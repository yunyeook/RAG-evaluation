"""
공통 함수 파일

"""
import json
import shutil
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


PDF_PATH = "data/ai_policy.pdf"
EVAL_PATH = "eval_questions.json"


def load_eval_questions(path=EVAL_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pdf(path=PDF_PATH):
    loader = PyPDFLoader(path)
    return loader.load()


def split_documents_token_based(docs, chunk_size=512, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


def reset_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)


def build_chroma(splits, embedding, persist_directory, collection_name="rag_eval", reset=True):
    if reset:
        reset_dir(persist_directory)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embedding,
        persist_directory=persist_directory,
        collection_name=collection_name
    )

    return vectorstore


def load_chroma(embedding, persist_directory, collection_name="rag_eval"):
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding,
        collection_name=collection_name
    )


def contains_required_context(docs, must_contain):
    """
    검색된 문서들 안에 정답 근거 키워드가 포함되는지 확인한다.
    must_contain에 있는 키워드가 모두 검색 결과 전체 텍스트에 들어 있으면 True.
    """
    full_text = "\n".join(doc.page_content for doc in docs).lower()

    for keyword in must_contain:
        if keyword.lower() not in full_text:
            return False

    return True


def answer_contains_keywords(answer, answer_keywords):
    """
    LLM 답변 안에 기대 키워드가 얼마나 포함되었는지 계산한다.
    """
    answer_lower = answer.lower()

    if not answer_keywords:
        return 0

    hit_count = 0

    for keyword in answer_keywords:
        if keyword.lower() in answer_lower:
            hit_count += 1

    return hit_count / len(answer_keywords)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def make_rag_chain():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """
다음 문서를 참고하여 답변하시오.

문서:
{context}

질문:
{question}

조건:
- 문서에 있는 내용만 근거로 답변하시오.
- 문서에 근거가 부족하면 "문서에서 근거를 찾을 수 없습니다."라고 답변하시오.
- 마크다운 문법은 사용하지 마시오.
"""
    )

    return prompt | llm


def run_rag_answer(retriever, question):
    chain = make_rag_chain()

    docs = retriever.invoke(question)
    context = format_docs(docs)

    result = chain.invoke({
        "context": context,
        "question": question
    })

    return result.content, docs


def print_result_table(rows):
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df