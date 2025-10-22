#!/usr/bin/env python3
"""
Chroma를 FAISS로 변환하는 스크립트

Usage:
    python convert_chroma_to_faiss.py --chroma-dir ./chroma_db --faiss-dir ./faiss_db
"""

import argparse
import os
import sys
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings


def convert_chroma_to_faiss(
    chroma_dir: str,
    faiss_dir: str,
    collection_name: Optional[str] = None,
    embedding_model: str = "text-embedding-ada-002",
) -> None:
    """
    Chroma 벡터 스토어를 FAISS 벡터 스토어로 변환합니다.

    Args:
        chroma_dir: Chroma 데이터베이스 디렉토리 경로
        faiss_dir: FAISS 저장 디렉토리 경로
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

    print(f"\n[1/4] Chroma 데이터베이스 로딩 중...")
    print(f"  - Chroma 디렉토리: {chroma_dir}")
    if collection_name:
        print(f"  - 컬렉션 이름: {collection_name}")

    # Embedding 함수 초기화
    embeddings = OpenAIEmbeddings(model=embedding_model)
    print(f"  - 임베딩 모델: {embedding_model}")

    # Chroma 로드
    if not os.path.exists(chroma_dir):
        raise FileNotFoundError(f"Chroma 디렉토리를 찾을 수 없습니다: {chroma_dir}")

    load_kwargs = {
        "embedding_function": embeddings,
        "persist_directory": chroma_dir,
    }
    if collection_name:
        load_kwargs["collection_name"] = collection_name

    chroma_db = Chroma(**load_kwargs)

    # 문서 개수 확인
    try:
        doc_count = chroma_db._collection.count()
        print(f"  ✓ {doc_count}개의 문서를 찾았습니다.")
    except Exception as e:
        print(f"  ⚠ 문서 개수를 확인할 수 없습니다: {e}")
        doc_count = "알 수 없음"

    print(f"\n[2/4] Chroma에서 모든 문서 가져오기...")
    # Chroma에서 모든 데이터 가져오기
    # similarity_search with very high k to get all documents
    all_docs = chroma_db.get()

    if not all_docs or not all_docs.get('documents'):
        raise ValueError("Chroma 데이터베이스가 비어있습니다.")

    # Document 객체로 변환
    from langchain.schema import Document
    documents = []
    for i, doc_text in enumerate(all_docs['documents']):
        metadata = all_docs['metadatas'][i] if all_docs.get('metadatas') else {}
        documents.append(Document(page_content=doc_text, metadata=metadata))

    print(f"  ✓ {len(documents)}개의 문서를 가져왔습니다.")

    print(f"\n[3/4] FAISS 벡터 스토어 생성 중...")
    # FAISS 생성
    faiss_db = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )
    print(f"  ✓ FAISS 벡터 스토어가 생성되었습니다.")
    print(f"  - 인덱스 크기: {faiss_db.index.ntotal} 벡터")

    print(f"\n[4/4] FAISS 저장 중...")
    # FAISS 저장
    os.makedirs(faiss_dir, exist_ok=True)
    faiss_db.save_local(faiss_dir)
    print(f"  ✓ FAISS 데이터베이스가 저장되었습니다: {faiss_dir}")

    print(f"\n✅ 변환 완료!")
    print(f"  - 입력: {chroma_dir}")
    print(f"  - 출력: {faiss_dir}")
    print(f"  - 변환된 문서 수: {len(documents)}")


def main():
    parser = argparse.ArgumentParser(
        description="Chroma 벡터 스토어를 FAISS로 변환합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 기본 사용법
  python convert_chroma_to_faiss.py --chroma-dir ./chroma_db --faiss-dir ./faiss_db

  # 컬렉션 이름 지정
  python convert_chroma_to_faiss.py --chroma-dir ./chroma_db --faiss-dir ./faiss_db --collection-name my-collection

  # 임베딩 모델 지정
  python convert_chroma_to_faiss.py --chroma-dir ./chroma_db --faiss-dir ./faiss_db --embedding-model text-embedding-3-large
        """
    )

    parser.add_argument(
        "--chroma-dir",
        type=str,
        required=True,
        help="Chroma 데이터베이스 디렉토리 경로"
    )

    parser.add_argument(
        "--faiss-dir",
        type=str,
        required=True,
        help="FAISS 저장 디렉토리 경로"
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
        convert_chroma_to_faiss(
            chroma_dir=args.chroma_dir,
            faiss_dir=args.faiss_dir,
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
