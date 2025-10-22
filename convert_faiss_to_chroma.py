#!/usr/bin/env python3
"""
FAISS를 Chroma로 변환하는 스크립트

Usage:
    python convert_faiss_to_chroma.py --faiss-dir ./faiss_db --chroma-dir ./chroma_db
"""

import argparse
import os
import sys
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings


def convert_faiss_to_chroma(
    faiss_dir: str,
    chroma_dir: str,
    collection_name: Optional[str] = None,
    embedding_model: str = "text-embedding-ada-002",
) -> None:
    """
    FAISS 벡터 스토어를 Chroma 벡터 스토어로 변환합니다.

    Args:
        faiss_dir: FAISS 데이터베이스 디렉토리 경로
        chroma_dir: Chroma 저장 디렉토리 경로
        collection_name: Chroma 컬렉션 이름 (선택사항)
        embedding_model: 사용할 OpenAI 임베딩 모델명
    """
    try:
        # langchain_chroma 먼저 시도 (최신 버전)
        from langchain_chroma import Chroma
        print("Using langchain_chroma package")
    except ImportError:
        # 대체로 langchain_community 사용
        from langchain_community.vectorstores import Chroma
        print("Using langchain_community.vectorstores.Chroma")

    print(f"\n[1/4] FAISS 데이터베이스 로딩 중...")
    print(f"  - FAISS 디렉토리: {faiss_dir}")

    # Embedding 함수 초기화
    embeddings = OpenAIEmbeddings(model=embedding_model)
    print(f"  - 임베딩 모델: {embedding_model}")

    # FAISS 로드
    if not os.path.exists(faiss_dir):
        raise FileNotFoundError(f"FAISS 디렉토리를 찾을 수 없습니다: {faiss_dir}")

    faiss_db = FAISS.load_local(
        faiss_dir,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    # 문서 개수 확인
    try:
        doc_count = faiss_db.index.ntotal
        print(f"  ✓ {doc_count}개의 벡터를 찾았습니다.")
    except Exception as e:
        print(f"  ⚠ 벡터 개수를 확인할 수 없습니다: {e}")
        doc_count = "알 수 없음"

    print(f"\n[2/4] FAISS에서 모든 문서 가져오기...")
    # FAISS의 docstore에서 모든 문서 가져오기
    documents = []

    # FAISS의 index_to_docstore_id와 docstore를 사용하여 모든 문서 가져오기
    if hasattr(faiss_db, 'index_to_docstore_id') and hasattr(faiss_db, 'docstore'):
        for i in range(faiss_db.index.ntotal):
            doc_id = faiss_db.index_to_docstore_id[i]
            doc = faiss_db.docstore.search(doc_id)
            if doc:
                documents.append(doc)
    else:
        # 대체 방법: similarity_search로 모든 문서 가져오기
        # 더미 쿼리로 k=매우 큰 수로 검색
        try:
            # 첫 번째 문서를 쿼리로 사용
            if faiss_db.index.ntotal > 0:
                # 임의의 텍스트로 검색하여 최대한 많은 문서 가져오기
                documents = faiss_db.similarity_search("", k=faiss_db.index.ntotal)
        except:
            raise ValueError("FAISS에서 문서를 가져올 수 없습니다.")

    if not documents:
        raise ValueError("FAISS 데이터베이스가 비어있거나 문서를 가져올 수 없습니다.")

    print(f"  ✓ {len(documents)}개의 문서를 가져왔습니다.")

    # 문서 미리보기
    if documents:
        print(f"  - 첫 번째 문서 미리보기: {documents[0].page_content[:100]}...")

    print(f"\n[3/4] Chroma 벡터 스토어 생성 중...")
    if collection_name:
        print(f"  - 컬렉션 이름: {collection_name}")

    # Chroma 생성
    create_kwargs = {
        "documents": documents,
        "embedding": embeddings,
        "persist_directory": chroma_dir,
    }
    if collection_name:
        create_kwargs["collection_name"] = collection_name

    chroma_db = Chroma.from_documents(**create_kwargs)

    print(f"  ✓ Chroma 벡터 스토어가 생성되었습니다.")

    # 문서 개수 확인
    try:
        chroma_count = chroma_db._collection.count()
        print(f"  - 저장된 문서 수: {chroma_count}")
    except Exception as e:
        print(f"  ⚠ 문서 개수를 확인할 수 없습니다: {e}")

    print(f"\n[4/4] Chroma 저장 완료")
    print(f"  ✓ Chroma 데이터베이스가 저장되었습니다: {chroma_dir}")

    print(f"\n✅ 변환 완료!")
    print(f"  - 입력: {faiss_dir}")
    print(f"  - 출력: {chroma_dir}")
    print(f"  - 변환된 문서 수: {len(documents)}")


def main():
    parser = argparse.ArgumentParser(
        description="FAISS 벡터 스토어를 Chroma로 변환합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 기본 사용법
  python convert_faiss_to_chroma.py --faiss-dir ./faiss_db --chroma-dir ./chroma_db

  # 컬렉션 이름 지정
  python convert_faiss_to_chroma.py --faiss-dir ./faiss_db --chroma-dir ./chroma_db --collection-name my-collection

  # 임베딩 모델 지정
  python convert_faiss_to_chroma.py --faiss-dir ./faiss_db --chroma-dir ./chroma_db --embedding-model text-embedding-3-large
        """
    )

    parser.add_argument(
        "--faiss-dir",
        type=str,
        required=True,
        help="FAISS 데이터베이스 디렉토리 경로"
    )

    parser.add_argument(
        "--chroma-dir",
        type=str,
        required=True,
        help="Chroma 저장 디렉토리 경로"
    )

    parser.add_argument(
        "--collection-name",
        type=str,
        default=None,
        help="Chroma 컬렉션 이름 (선택사항)"
    )

    parser.add_argument(
        "--embedding-model",
        type=str,
        default="text-embedding-ada-002",
        help="OpenAI 임베딩 모델명 (기본값: text-embedding-ada-002)"
    )

    args = parser.parse_args()

    try:
        convert_faiss_to_chroma(
            faiss_dir=args.faiss_dir,
            chroma_dir=args.chroma_dir,
            collection_name=args.collection_name,
            embedding_model=args.embedding_model,
        )
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
