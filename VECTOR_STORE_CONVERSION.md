# 벡터 스토어 변환 가이드

이 문서는 Chroma와 FAISS 벡터 스토어 간 변환 방법을 설명합니다.

## 개요

LangChain 프로젝트에서 벡터 스토어를 변환해야 할 때 사용할 수 있는 두 개의 스크립트를 제공합니다:

- **convert_chroma_to_faiss.py** - Chroma → FAISS 변환
- **convert_faiss_to_chroma.py** - FAISS → Chroma 변환

## 사전 요구사항

### 필요한 패키지 설치

```bash
# Chroma 패키지
pip install langchain-chroma chromadb

# FAISS 패키지
pip install faiss-cpu  # CPU 버전
# 또는
pip install faiss-gpu  # GPU 버전

# LangChain 및 OpenAI
pip install langchain langchain-community langchain-openai

# 기타 의존성
pip install sentence-transformers
```

### 환경 변수 설정

OpenAI API 키가 필요합니다:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## 사용 방법

### 1. Chroma → FAISS 변환

#### 기본 사용법

```bash
python convert_chroma_to_faiss.py \
  --chroma-dir ./path/to/chroma_db \
  --faiss-dir ./path/to/faiss_db
```

#### 컬렉션 이름 지정

Chroma에서 특정 컬렉션을 변환할 경우:

```bash
python convert_chroma_to_faiss.py \
  --chroma-dir ./path/to/chroma_db \
  --faiss-dir ./path/to/faiss_db \
  --collection-name "my-collection"
```

#### 임베딩 모델 지정

```bash
python convert_chroma_to_faiss.py \
  --chroma-dir ./path/to/chroma_db \
  --faiss-dir ./path/to/faiss_db \
  --embedding-model "text-embedding-3-large"
```

#### 전체 옵션

```bash
python convert_chroma_to_faiss.py --help
```

**옵션:**
- `--chroma-dir` (필수): Chroma 데이터베이스 디렉토리 경로
- `--faiss-dir` (필수): FAISS 저장 디렉토리 경로
- `--collection-name` (선택): Chroma 컬렉션 이름
- `--embedding-model` (선택): OpenAI 임베딩 모델명 (기본값: text-embedding-ada-002)

### 2. FAISS → Chroma 변환

#### 기본 사용법

```bash
python convert_faiss_to_chroma.py \
  --faiss-dir ./path/to/faiss_db \
  --chroma-dir ./path/to/chroma_db
```

#### 컬렉션 이름 지정

Chroma에 특정 컬렉션 이름으로 저장할 경우:

```bash
python convert_faiss_to_chroma.py \
  --faiss-dir ./path/to/faiss_db \
  --chroma-dir ./path/to/chroma_db \
  --collection-name "my-collection"
```

#### 임베딩 모델 지정

```bash
python convert_faiss_to_chroma.py \
  --faiss-dir ./path/to/faiss_db \
  --chroma-dir ./path/to/chroma_db \
  --embedding-model "text-embedding-3-large"
```

#### 전체 옵션

```bash
python convert_faiss_to_chroma.py --help
```

**옵션:**
- `--faiss-dir` (필수): FAISS 데이터베이스 디렉토리 경로
- `--chroma-dir` (필수): Chroma 저장 디렉토리 경로
- `--collection-name` (선택): Chroma 컬렉션 이름
- `--embedding-model` (선택): OpenAI 임베딩 모델명 (기본값: text-embedding-ada-002)

## 실제 예시

### 예시 1: 기본 변환

```bash
# Chroma → FAISS
python convert_chroma_to_faiss.py \
  --chroma-dir "./Ch02. RAG/directory/chroma" \
  --faiss-dir "./Ch02. RAG/directory/faiss_index"

# FAISS → Chroma
python convert_faiss_to_chroma.py \
  --faiss-dir "./Ch02. RAG/directory/faiss_index" \
  --chroma-dir "./Ch02. RAG/directory/chroma_new"
```

### 예시 2: 고급 임베딩 모델 사용

```bash
# text-embedding-3-large 모델 사용
python convert_chroma_to_faiss.py \
  --chroma-dir "./data/chroma" \
  --faiss-dir "./data/faiss" \
  --embedding-model "text-embedding-3-large"
```

### 예시 3: 여러 컬렉션 변환

```bash
# 컬렉션별로 변환
for collection in "collection1" "collection2" "collection3"; do
  python convert_chroma_to_faiss.py \
    --chroma-dir "./chroma_db" \
    --faiss-dir "./faiss_db_${collection}" \
    --collection-name "${collection}"
done
```

## 주의사항

### 1. 임베딩 모델 일관성

**중요**: 원본 벡터 스토어를 만들 때 사용한 임베딩 모델과 **동일한 모델**을 사용해야 합니다.

```bash
# ❌ 잘못된 예: 원본은 ada-002로 만들었는데 3-large로 변환
python convert_chroma_to_faiss.py \
  --chroma-dir ./chroma_ada002 \
  --faiss-dir ./faiss_output \
  --embedding-model "text-embedding-3-large"  # 원본과 다른 모델!

# ✅ 올바른 예: 원본과 동일한 모델 사용
python convert_chroma_to_faiss.py \
  --chroma-dir ./chroma_ada002 \
  --faiss-dir ./faiss_output \
  --embedding-model "text-embedding-ada-002"  # 원본과 동일한 모델
```

### 2. 디렉토리 확인

- 입력 디렉토리가 존재하는지 확인하세요
- 출력 디렉토리는 자동으로 생성됩니다
- 기존 데이터를 덮어쓰지 않도록 주의하세요

### 3. 메타데이터 보존

두 스크립트 모두 문서의 메타데이터를 보존합니다.

### 4. 대용량 데이터베이스

대용량 벡터 스토어를 변환할 때는:
- 충분한 메모리가 있는지 확인
- OpenAI API rate limit 고려
- 네트워크 연결 안정성 확인

## 문제 해결

### OpenAI API 키 오류

```
Error: OpenAI API key not found
```

**해결방법:**
```bash
export OPENAI_API_KEY="your-api-key"
```

### 디렉토리를 찾을 수 없음

```
FileNotFoundError: 디렉토리를 찾을 수 없습니다
```

**해결방법:**
- 경로가 올바른지 확인
- 절대 경로 또는 상대 경로 사용
- 디렉토리 권한 확인

### 문서를 가져올 수 없음

```
ValueError: 데이터베이스가 비어있습니다
```

**해결방법:**
- 원본 벡터 스토어에 데이터가 있는지 확인
- 올바른 컬렉션 이름을 지정했는지 확인
- 임베딩 모델이 원본과 일치하는지 확인

### FAISS 역직렬화 경고

```
allow_dangerous_deserialization=True
```

이는 FAISS의 pickle 파일을 로드하기 위해 필요한 옵션입니다. 신뢰할 수 있는 소스의 파일만 변환하세요.

## 지원되는 임베딩 모델

### OpenAI 모델

- `text-embedding-ada-002` (기본값, 1536 차원)
- `text-embedding-3-small` (1536 차원)
- `text-embedding-3-large` (3072 차원)

### 다른 임베딩 모델 사용

HuggingFace 또는 다른 임베딩을 사용하려면 스크립트를 수정해야 합니다:

```python
# convert_*.py 파일에서
from langchain.embeddings import HuggingFaceBgeEmbeddings

embeddings = HuggingFaceBgeEmbeddings(model_name='BAAI/bge-m3')
```

## 성능 비교

### Chroma vs FAISS

| 특성 | Chroma | FAISS |
|------|--------|-------|
| **속도** | 중간 | 매우 빠름 |
| **메모리** | 중간 | 효율적 |
| **확장성** | 좋음 | 매우 좋음 |
| **메타데이터** | 풍부한 지원 | 기본적 지원 |
| **설치** | 쉬움 | 중간 |
| **프로덕션** | 적합 | 매우 적합 |

### 사용 권장사항

**Chroma 사용 권장:**
- 개발 및 프로토타이핑
- 풍부한 메타데이터 필터링 필요
- 간단한 설정 선호

**FAISS 사용 권장:**
- 대규모 프로덕션 환경
- 최고 성능 필요
- 수백만 개 이상의 벡터

## 추가 리소스

- [LangChain 문서](https://python.langchain.com/docs/integrations/vectorstores/)
- [Chroma 문서](https://docs.trychroma.com/)
- [FAISS 문서](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)

## 라이센스

이 스크립트는 프로젝트의 라이센스를 따릅니다.
