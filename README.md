# RAG Evaluation Playground

LangChain 기반 RAG(Retrieval Augmented Generation) 프로젝트에서 자주 튜닝하는 요소들을 실험하기 위한 예제 프로젝트입니다.

이 프로젝트는 PDF 문서를 로딩하고, Chunking, Embedding, Vector DB 저장, Retriever 검색, LLM 답변 생성을 수행합니다.
또한 Chunk size, Top-K, Similarity Search, MMR, Embedding Model, Hybrid Search, Similarity Threshold, 환각 방지 Prompt 등을 비교할 수 있는 실험 코드를 포함합니다.

---

## 1. 프로젝트 목적

이 프로젝트의 목적은 단순히 RAG를 구현하는 것이 아니라, RAG 품질에 영향을 주는 주요 요소들을 직접 비교하고 설명할 수 있도록 만드는 것입니다.

주요 실험 항목은 다음과 같습니다.

- Chunk size가 검색 품질에 미치는 영향
- Similarity Search와 MMR의 차이
- OpenAI Embedding과 BGE-M3 Embedding 비교
- Top-K 값이 검색 품질과 응답 품질에 미치는 영향
- Similarity Threshold를 통한 낮은 신뢰도 문서 필터링
- Hybrid Search(BM25 + Vector Search) 구현
- 환각(Hallucination)을 줄이기 위한 Prompt 설계
- Vector DB 데이터 갱신 방식
- 검색 품질과 답변 품질 평가

---

## 2. 기술 스택

- Python 3.11 권장
- LangChain
- LangChain OpenAI
- LangChain Chroma
- LangChain Community
- Chroma DB
- OpenAI Embeddings
- PyPDFLoader
- RecursiveCharacterTextSplitter
- BM25Retriever
- EnsembleRetriever
- pandas
- python-dotenv

BGE-M3 임베딩 모델 비교를 위해 선택적으로 아래 패키지도 사용합니다.

- langchain-huggingface
- sentence-transformers

---

## 3. 프로젝트 구조

```text
rag-evaluation-playground/
├── data/
│   └── ai_policy.pdf
│
├── eval_questions.json
├── rag_eval_utils.py
│
├── 01_eval_chunk_size.py
├── 02_eval_similarity_vs_mmr.py
├── 03_eval_embedding_models.py
├── 04_eval_top_k.py
├── 05_hallucination_guard_prompt.py
├── 06_similarity_threshold.py
├── 07_hybrid_search.py
├── 08_update_vector_db.py
├── 09_eval_answer_quality.py
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. 설치 방법

### 1) 가상환경 생성

Windows PowerShell 기준입니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

Mac/Linux 기준입니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

---

### 2) 패키지 설치

```bash
pip install langchain langchain-openai langchain-community langchain-chroma langchain-text-splitters chromadb pypdf tiktoken python-dotenv pandas rank_bm25
```

BGE-M3 임베딩 모델 비교까지 실행하려면 추가로 설치합니다.

```bash
pip install langchain-huggingface sentence-transformers
```

---

### 3) 환경변수 설정

프로젝트 루트에 `.env` 파일을 생성합니다.

```env
OPENAI_API_KEY=your_openai_api_key
```

---

### 4) PDF 파일 준비

`data/` 폴더를 만들고 실험할 PDF 파일을 넣습니다.

```text
data/ai_policy.pdf
```

예제 코드에서는 기본 PDF 경로를 아래와 같이 사용합니다.

```python
PDF_PATH = "data/ai_policy.pdf"
```

다른 PDF를 사용하려면 `rag_eval_utils.py`의 `PDF_PATH` 값을 변경하거나, 각 코드에서 직접 경로를 수정하면 됩니다.

---

## 5. 평가용 질문 파일

`eval_questions.json`은 RAG 검색 품질과 답변 품질을 평가하기 위한 질문 세트입니다.

예시:

```json
[
  {
    "id": "q1",
    "question": "AI 윤리 원칙에는 어떤 항목이 포함되나요?",
    "must_contain": ["윤리", "원칙"],
    "answer_keywords": ["윤리", "공정성", "투명성"]
  },
  {
    "id": "q2",
    "question": "AI 정책에서 개인정보 보호는 어떻게 설명하나요?",
    "must_contain": ["개인정보", "보호"],
    "answer_keywords": ["개인정보", "보호"]
  },
  {
    "id": "q3",
    "question": "AI 활용 시 주의해야 할 점은 무엇인가요?",
    "must_contain": ["주의", "AI"],
    "answer_keywords": ["주의", "검토", "책임"]
  }
]
```

각 필드의 의미는 다음과 같습니다.

| 필드            | 의미                                      |
| --------------- | ----------------------------------------- |
| id              | 평가 질문 식별자                          |
| question        | 사용자 질문                               |
| must_contain    | 검색된 문서에 포함되어야 하는 근거 키워드 |
| answer_keywords | LLM 답변에 포함되면 좋은 핵심 키워드      |

`must_contain`은 검색 품질을 평가하는 데 사용합니다.
`answer_keywords`는 답변 품질을 간단히 확인하는 데 사용합니다.

---

## 6. 공통 유틸 파일

### `rag_eval_utils.py`

RAG 실험에서 반복적으로 사용하는 공통 함수를 모아둔 파일입니다.

주요 역할은 다음과 같습니다.

- PDF 문서 로딩
- 평가 질문 로딩
- 문서 Chunking
- Chroma Vector DB 생성
- Chroma Vector DB 로딩
- 검색 결과에 필요한 문맥이 포함되었는지 확인
- 답변에 기대 키워드가 포함되었는지 확인
- RAG Chain 생성
- 실험 결과를 표 형태로 출력

다른 RAG 프로젝트에서 재사용할 때는 이 파일을 그대로 가져가고, 아래 값만 프로젝트에 맞게 수정하면 됩니다.

```python
PDF_PATH = "data/ai_policy.pdf"
EVAL_PATH = "eval_questions.json"
```

또는 함수 호출 시 PDF 경로와 평가 질문 경로를 직접 넘기도록 수정할 수 있습니다.

---

## 7. 실험 파일 설명

### 1) `01_eval_chunk_size.py`

Chunk size가 검색 품질에 미치는 영향을 실험하는 코드입니다.

비교하는 값:

```python
chunk_sizes = [256, 512, 1024]
```

측정 항목:

- Chunk size
- Chunk overlap
- 생성된 chunk 개수
- 필요한 문맥 포함 비율
- 평균 검색 시간

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Chunk 사이즈가 검색 품질에 미치는 영향은 무엇인가?

다른 RAG 프로젝트에서 활용할 때는 `chunk_sizes` 값만 바꾸면 됩니다.

예시:

```python
chunk_sizes = [300, 500, 800, 1200]
```

프로젝트 문서 특성에 따라 짧은 FAQ 문서는 작은 chunk가 적합할 수 있고, 긴 보고서나 논문은 더 큰 chunk가 적합할 수 있습니다.

---

### 2) `02_eval_similarity_vs_mmr.py`

Similarity Search와 MMR(Max Marginal Relevance)을 비교하는 코드입니다.

비교 대상:

- Similarity Search
- MMR Search

Similarity Search는 질문과 가장 유사한 문서를 순서대로 가져옵니다.
MMR은 질문과의 관련성뿐만 아니라 문서 간 중복도 함께 고려하여 더 다양한 문서를 가져옵니다.

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Similarity와 MMR의 차이는 무엇인가?

다른 RAG 프로젝트에서 활용할 때는 아래 값을 조정하면 됩니다.

```python
search_kwargs={
    "k": 3,
    "fetch_k": 20,
    "lambda_mult": 0.5
}
```

각 값의 의미는 다음과 같습니다.

| 값          | 의미                               |
| ----------- | ---------------------------------- |
| k           | 최종으로 가져올 문서 개수          |
| fetch_k     | MMR이 후보로 먼저 가져올 문서 개수 |
| lambda_mult | 관련성과 다양성의 균형             |

`lambda_mult`가 높을수록 질문과의 유사도를 더 중시하고, 낮을수록 다양성을 더 중시합니다.

---

### 3) `03_eval_embedding_models.py`

Embedding 모델에 따른 검색 품질 차이를 비교하는 코드입니다.

비교 대상:

- OpenAI `text-embedding-3-small`
- BGE-M3 `BAAI/bge-m3`

측정 항목:

- 필요한 문맥 포함 비율
- Vector DB 생성 시간
- 평균 검색 시간

이 코드는 다음 질문에 답하기 위한 실험입니다.

> OpenAI 임베딩 모델과 BGE-M3 같은 모델의 차이는 무엇인가?

다른 RAG 프로젝트에서 활용할 때는 임베딩 모델만 바꾸면 됩니다.

OpenAI Embedding 예시:

```python
OpenAIEmbeddings(model="text-embedding-3-small")
```

BGE-M3 예시:

```python
HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
```

보안상 외부 API 사용이 어려운 프로젝트에서는 BGE-M3 같은 오픈소스 모델을 고려할 수 있습니다.
반대로 빠르게 구현하고 운영 부담을 줄이고 싶다면 OpenAI Embedding을 사용할 수 있습니다.

---

### 4) `04_eval_top_k.py`

Top-K 값이 검색 품질에 미치는 영향을 실험하는 코드입니다.

비교하는 값:

```python
top_k_values = [1, 3, 5, 10]
```

측정 항목:

- Top-K
- 필요한 문맥 포함 비율
- 평균 검색 시간
- 평균 context 길이

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Top-K 값이 품질에 미치는 영향은 무엇인가?

Top-K가 작으면 context가 짧아지고 비용이 줄어들 수 있지만, 필요한 근거가 빠질 수 있습니다.
Top-K가 크면 필요한 문서가 포함될 가능성은 높아지지만, 노이즈와 토큰 비용이 증가할 수 있습니다.

다른 RAG 프로젝트에서 활용할 때는 아래 값을 바꾸면 됩니다.

```python
top_k_values = [3, 5, 8]
```

---

### 5) `05_hallucination_guard_prompt.py`

환각을 줄이기 위한 Prompt를 적용한 RAG 질의응답 코드입니다.

주요 Prompt 규칙:

- 제공된 문서 내용만 근거로 답변
- 문서에 없는 내용은 추측하지 않음
- 근거가 부족하면 “문서에서 근거를 찾을 수 없습니다.”라고 답변
- 참고한 문서의 source와 page 출력
- temperature=0으로 응답 변동성 감소

이 코드는 다음 질문에 답하기 위한 실험입니다.

> 환각을 줄이기 위해 어떤 노력을 했는가?

다른 RAG 프로젝트에서 활용할 때는 Prompt의 규칙 부분을 프로젝트 도메인에 맞게 수정하면 됩니다.

예를 들어 의료, 법률, 사내 규정 문서 기반 RAG에서는 아래와 같은 문구를 추가할 수 있습니다.

```text
문서에 명시되지 않은 정책이나 절차는 추측하지 마시오.
답변은 반드시 제공된 문서에 근거해야 합니다.
```

---

### 6) `06_similarity_threshold.py`

Similarity Threshold를 적용하여 관련성이 낮은 문서를 필터링하는 코드입니다.

이 코드는 `similarity_search_with_score()`를 사용해 검색 결과와 점수를 함께 확인합니다.

목적:

- 검색 점수가 낮은 문서를 context에서 제외
- 관련 문서가 없을 때 답변 제한
- 환각 가능성 감소

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Similarity threshold는 왜 필요한가?

주의할 점은 Vector DB마다 score 해석 방식이 다를 수 있다는 점입니다.
Chroma에서는 score가 distance 계열로 해석되는 경우가 많아서, 일반적으로 값이 낮을수록 더 유사한 결과일 수 있습니다.

따라서 threshold 값은 직접 검색 결과를 출력해보고 조정해야 합니다.

```python
threshold = 0.5
```

다른 RAG 프로젝트에서는 실제 score 분포를 먼저 확인한 뒤 threshold를 설정하는 것이 좋습니다.

---

### 7) `07_hybrid_search.py`

Hybrid Search를 실험하는 코드입니다.

비교 대상:

- Vector 검색만 사용
- BM25 키워드 검색만 사용
- BM25 + Vector Hybrid Search

Hybrid Search는 `BM25Retriever`와 `Vector Retriever`를 만든 뒤 `EnsembleRetriever`로 결합합니다.

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Hybrid Search는 어떻게 구현하는가?

핵심 코드:

```python
bm25_retriever = BM25Retriever.from_documents(splits)
bm25_retriever.k = 3

vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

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
```

다른 RAG 프로젝트에서 활용할 때는 weights 값을 조정할 수 있습니다.

```python
weights=[0.3, 0.7]
```

예를 들어 전문 용어, 약어, 코드명 검색이 중요하면 BM25 비중을 높일 수 있고, 의미 기반 검색이 중요하면 Vector 비중을 높일 수 있습니다.

---

### 8) `08_update_vector_db.py`

Vector DB에 저장된 문서를 갱신하는 코드입니다.

문서가 수정되었을 때 기존 벡터를 삭제하고 새 문서를 다시 임베딩하여 저장합니다.

이 코드는 다음 질문에 답하기 위한 실험입니다.

> Vector DB에 저장된 데이터가 바뀌면 어떻게 반영하는가?

처리 흐름:

```text
기존 문서 조회 → 기존 chunk 삭제 → PDF 다시 로딩 → Chunk 재분할 → 재임베딩 → Vector DB 저장
```

다른 RAG 프로젝트에서 활용할 때는 문서별 고유 ID 또는 metadata를 기준으로 기존 문서를 삭제해야 합니다.

예시:

```python
existing = vectorstore.get(
    where={"source": source_name}
)
```

운영 환경에서는 보통 아래와 같은 metadata를 함께 저장합니다.

- document_id
- source
- version
- uploaded_by
- created_at
- updated_at
- access_role
- category

---

### 9) `09_eval_answer_quality.py`

검색 품질과 답변 품질을 함께 확인하는 코드입니다.

평가 항목:

- 검색 결과에 필요한 문맥이 포함되었는지
- LLM 답변에 기대 키워드가 포함되었는지
- 답변 일부 미리보기

이 코드는 다음 질문에 답하기 위한 실험입니다.

> RAG 시스템의 성능은 어떻게 평가하는가?

이 코드는 간단한 키워드 기반 평가입니다.
정교한 평가를 하고 싶다면 RAGAS 같은 평가 프레임워크를 추가로 사용할 수 있습니다.

다른 RAG 프로젝트에서 활용할 때는 `eval_questions.json`의 질문과 정답 키워드를 프로젝트 도메인에 맞게 바꾸면 됩니다.

---

## 8. 실행 순서

처음 실행할 때는 아래 순서로 실행하는 것을 권장합니다.

```bash
python 01_eval_chunk_size.py
python 02_eval_similarity_vs_mmr.py
python 03_eval_embedding_models.py
python 04_eval_top_k.py
python 07_hybrid_search.py
python 09_eval_answer_quality.py
```

아래 파일은 직접 질문을 입력하는 대화형 코드입니다.

```bash
python 05_hallucination_guard_prompt.py
python 06_similarity_threshold.py
```

문서 갱신 테스트가 필요할 때는 아래 파일을 실행합니다.

```bash
python 08_update_vector_db.py
```

---

## 9. 각 실험과 예상 질문 연결

| 예상 질문                                      | 실행 파일                                                        |
| ---------------------------------------------- | ---------------------------------------------------------------- |
| Chunk size가 검색 품질에 미치는 영향은?        | `01_eval_chunk_size.py`                                          |
| Similarity와 MMR의 차이는?                     | `02_eval_similarity_vs_mmr.py`                                   |
| OpenAI Embedding과 BGE-M3 차이는?              | `03_eval_embedding_models.py`                                    |
| Top-K 값이 품질에 미치는 영향은?               | `04_eval_top_k.py`                                               |
| 환각을 줄이기 위해 어떤 노력을 했는가?         | `05_hallucination_guard_prompt.py`, `06_similarity_threshold.py` |
| Hybrid Search는 어떻게 구현하는가?             | `07_hybrid_search.py`                                            |
| 문서가 수정되면 Vector DB는 어떻게 갱신하는가? | `08_update_vector_db.py`                                         |
| 검색 품질과 답변 품질은 어떻게 평가하는가?     | `09_eval_answer_quality.py`                                      |

---

## 10. 다른 RAG 프로젝트에서 재사용하는 방법

이 프로젝트를 다른 RAG 프로젝트에서 활용하려면 아래 순서로 수정하면 됩니다.

### 1) PDF 또는 문서 경로 변경

`rag_eval_utils.py`에서 기본 문서 경로를 변경합니다.

```python
PDF_PATH = "data/ai_policy.pdf"
```

예를 들어 강의자료 기반 RAG라면 다음처럼 수정할 수 있습니다.

```python
PDF_PATH = "data/class_material.pdf"
```

---

### 2) 평가 질문 변경

`eval_questions.json`을 프로젝트 도메인에 맞게 수정합니다.

예를 들어 교육 서비스 RAG라면:

```json
[
  {
    "id": "q1",
    "question": "학생의 퀴즈 결과를 바탕으로 어떤 보완 학습이 필요한가요?",
    "must_contain": ["퀴즈", "오답"],
    "answer_keywords": ["보완", "학습", "오답"]
  }
]
```

---

### 3) Chunk size 실험

문서 길이와 구조에 따라 chunk size를 조정합니다.

짧은 FAQ나 정책 문서:

```python
chunk_sizes = [256, 512]
```

긴 보고서나 논문:

```python
chunk_sizes = [512, 1024, 1500]
```

---

### 4) Top-K 실험

질문에 필요한 근거가 보통 한 문단이면 작은 Top-K를 사용하고, 여러 근거를 종합해야 한다면 Top-K를 늘릴 수 있습니다.

```python
top_k_values = [3, 5, 10]
```

---

### 5) Retriever 방식 선택

단순한 문서 검색이면 Similarity Search부터 시작합니다.

```python
search_type="similarity"
```

중복 문서가 많이 검색되면 MMR을 사용합니다.

```python
search_type="mmr"
```

전문 용어, 이름, 코드명, 약어가 중요하면 Hybrid Search를 고려합니다.

```python
BM25Retriever + Vector Retriever
```

---

### 6) Threshold 설정

검색 결과 점수를 출력한 뒤, 관련성이 낮은 문서가 포함되지 않도록 threshold를 조정합니다.

```python
threshold = 0.5
```

Chroma의 score는 환경과 설정에 따라 해석이 달라질 수 있으므로, 실제 검색 결과를 먼저 확인해야 합니다.

---

### 7) Prompt 수정

프로젝트 도메인에 따라 환각 방지 Prompt를 수정합니다.

예시:

```text
제공된 문서에 없는 내용은 추측하지 마시오.
문서에서 근거를 찾을 수 없으면 근거가 없다고 답변하시오.
답변에는 사용한 문서명과 페이지를 포함하시오.
```

---

### 8) 권한 필터링 추가

내부 문서 기반 RAG에서는 사용자 권한에 따라 검색 범위를 제한해야 합니다.

예시 metadata:

```python
metadata={
    "source": "class_material.pdf",
    "teacher_id": "T001",
    "subject": "math",
    "grade": "6"
}
```

검색 시 필터링 예시:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 3,
        "filter": {
            "teacher_id": "T001"
        }
    }
)
```

이렇게 하면 특정 사용자나 특정 권한 범위의 문서만 검색할 수 있습니다.

---

## 11. 실험 결과 해석 기준

### 1) Context Hit Rate

검색된 문서 안에 정답 근거가 포함된 비율입니다.

예시:

```text
평가 질문 10개 중 8개에서 정답 근거 문서가 검색됨
Context Hit Rate = 8 / 10 = 0.8
```

이 값이 높을수록 Retriever가 필요한 문맥을 잘 가져온다는 의미입니다.

---

### 2) Average Retrieval Time

질문 하나당 평균 검색 시간입니다.

검색 시간이 짧을수록 응답 속도에 유리합니다.
다만 검색 시간이 조금 늘어나더라도 검색 품질이 크게 좋아진다면 더 좋은 선택일 수 있습니다.

---

### 3) Average Context Length

LLM에게 전달되는 평균 context 길이입니다.

context가 길수록 더 많은 정보를 제공할 수 있지만, 토큰 비용과 응답 시간이 증가할 수 있습니다.
또한 관련 없는 정보가 많아지면 답변 품질이 떨어질 수 있습니다.

---

### 4) Answer Keyword Score

LLM 답변에 기대 키워드가 얼마나 포함되었는지 확인하는 간단한 지표입니다.

정교한 평가 지표는 아니지만, 실습 단계에서 답변 품질을 빠르게 비교하는 데 사용할 수 있습니다.

---

## 12. 주의사항

### 1) 같은 문서 반복 저장 주의

문서 저장 코드를 반복 실행하면 Vector DB에 동일 문서가 중복 저장될 수 있습니다.

실험 코드에서는 `reset=True`를 사용하여 기존 저장소를 삭제하고 다시 생성합니다.

```python
build_chroma(..., reset=True)
```

운영 환경에서는 전체 삭제보다 문서 ID 기준으로 기존 문서만 삭제하고 갱신하는 방식이 적합합니다.

---

### 2) 임베딩 모델 변경 시 재임베딩 필요

문서를 저장할 때 사용한 임베딩 모델과 검색할 때 사용하는 임베딩 모델은 동일해야 합니다.

임베딩 모델을 바꾸면 기존 Vector DB를 그대로 사용하지 말고 다시 임베딩해야 합니다.

---

### 3) 평가 질문 품질 중요

평가 질문이 부정확하면 실험 결과도 신뢰하기 어렵습니다.

좋은 평가 질문은 다음 조건을 만족해야 합니다.

- 실제 사용자가 물어볼 만한 질문
- 정답 근거가 문서 안에 존재하는 질문
- 근거 키워드가 명확한 질문
- 너무 쉽거나 너무 모호하지 않은 질문

---

### 4) Chunk size는 정답이 고정되어 있지 않음

항상 512가 좋거나 항상 1024가 좋은 것은 아닙니다.

문서의 길이, 문단 구조, 질문 유형, 임베딩 모델, Top-K 설정에 따라 적절한 chunk size가 달라집니다.

---

### 5) RAG는 환각을 완전히 제거하지 않음

RAG는 환각을 줄이는 데 도움을 주지만 완전히 제거하지는 못합니다.

검색된 문서가 부정확하거나, 질문과 관련 없는 문서가 context에 포함되면 여전히 잘못된 답변이 생성될 수 있습니다.

따라서 다음과 같은 보완이 필요합니다.

- 검색 품질 튜닝
- Prompt 제한
- 출처 제공
- Similarity Threshold 적용
- Reranking 적용
- 답변 평가

---

## 13. Git에 올릴 때 제외하면 좋은 파일

`.gitignore` 예시입니다.

```gitignore
.venv/
__pycache__/
*.pyc

.env

chroma_db/
experiments/

.DS_Store
.idea/
.vscode/
```

Vector DB 파일과 실험 결과 폴더는 용량이 커질 수 있으므로 일반적으로 Git에 올리지 않는 것이 좋습니다.

---

## 14. 전체 실행 예시

```bash
python 01_eval_chunk_size.py
python 02_eval_similarity_vs_mmr.py
python 04_eval_top_k.py
python 07_hybrid_search.py
python 09_eval_answer_quality.py
```

실행 후 출력되는 표를 비교하여 어떤 설정이 가장 좋은지 판단합니다.

예시 해석:

```text
chunk_size=512에서 context_hit_rate가 높고 검색 시간도 적절하다면,
해당 프로젝트에서는 512가 가장 균형 잡힌 chunk size라고 판단할 수 있다.
```
