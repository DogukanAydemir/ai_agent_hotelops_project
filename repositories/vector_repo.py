"""ChromaDB persistent vector repository with Gemini embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import SecretStr

from config.settings import Settings, get_settings
from domain.exceptions import KnowledgeBaseError
from domain.models import KnowledgeDocument, utc_now_iso

HOTEL_KNOWLEDGE_COLLECTION: Final[str] = "hotel_knowledge"
LEARNED_LESSONS_COLLECTION: Final[str] = "learned_lessons"


def _default_knowledge_seed() -> list[KnowledgeDocument]:
    """Return initial hotel policy, dining, and announcement documents."""
    now = utc_now_iso()
    return [
        KnowledgeDocument(
            doc_id="policy_checkin_checkout",
            content=(
                "Standard check-in begins at 15:00 and standard check-out is at 12:00 noon. "
                "Eligible VIP and direct-booking guests may request complimentary late "
                "check-out subject to room availability."
            ),
            source="hotel_policy_manual",
            category="policy",
            doc_type="policy",
            updated_at=now,
        ),
        KnowledgeDocument(
            doc_id="policy_pets_and_smoking",
            content=(
                "The hotel is 100% non-smoking across all suites, balconies, and indoor "
                "lounges. Small pets up to 10 kg are welcome in designated pet-friendly "
                "suites on Floor 2 with prior notice."
            ),
            source="hotel_policy_manual",
            category="policy",
            doc_type="policy",
            updated_at=now,
        ),
        KnowledgeDocument(
            doc_id="dining_breakfast_menu",
            content=(
                "Mezzanine Breakfast Lounge offers freshly baked pastries, organic eggs, "
                "seasonal fruit, vegan oat-milk chia bowls, gluten-free bread on request, "
                "and specialty espresso. In-room breakfast delivery is available."
            ),
            source="culinary_guide",
            category="dining",
            doc_type="menu",
            updated_at=now,
        ),
        KnowledgeDocument(
            doc_id="dining_room_service_menu",
            content=(
                "24-hour In-Room Dining serves artisanal soups, grilled sea bass, "
                "plant-based truffle risotto, nut-free desserts, and curated wines. "
                "Guests with allergies should notify the concierge for dedicated prep."
            ),
            source="culinary_guide",
            category="dining",
            doc_type="menu",
            updated_at=now,
        ),
        KnowledgeDocument(
            doc_id="amenities_spa_and_pool",
            content=(
                "Aurelia Thermal Spa features a Turkish hammam, Finnish sauna, and quiet "
                "relaxation suites. Rooftop Infinity Pool provides heated loungers and "
                "complimentary sunscreen; children under 12 must be accompanied by an adult."
            ),
            source="wellness_guide",
            category="amenities",
            doc_type="policy",
            updated_at=now,
        ),
        KnowledgeDocument(
            doc_id="announcement_jazz_evening",
            content=(
                "Daily Announcement: Tonight's Atrium Jazz Quartet performs from 19:30 to "
                "22:00 with complimentary welcome mocktails for in-house guests."
            ),
            source="daily_concierge_brief",
            category="events",
            doc_type="announcement",
            updated_at=now,
        ),
    ]


class VectorRepository:
    """Persistent ChromaDB repository managing `hotel_knowledge` and `learned_lessons`."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        embedding_function: Embeddings | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize persistent ChromaDB collections and optional embedding adapter."""
        self._settings = settings or get_settings()
        self.persist_dir = (
            Path(persist_dir) if persist_dir is not None else self._settings.CHROMA_PERSIST_DIR
        )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings: Embeddings | None = embedding_function

        try:
            self._client: chromadb.ClientAPI | None = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collections: dict[str, chromadb.Collection] = {
                HOTEL_KNOWLEDGE_COLLECTION: self._client.get_or_create_collection(
                    name=HOTEL_KNOWLEDGE_COLLECTION,
                    metadata={"hnsw:space": "cosine"},
                ),
                LEARNED_LESSONS_COLLECTION: self._client.get_or_create_collection(
                    name=LEARNED_LESSONS_COLLECTION,
                    metadata={"hnsw:space": "cosine"},
                ),
            }
        except Exception as exc:
            raise KnowledgeBaseError(f"Failed to initialize ChromaDB: {exc}") from exc

    def _get_embeddings(self) -> Embeddings:
        """Return configured embeddings or instantiate GoogleGenerativeAIEmbeddings."""
        if self._embeddings is not None:
            return self._embeddings
        if not self._settings.has_gemini_api_key:
            raise KnowledgeBaseError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env "
                "or provide an Embeddings instance."
            )
        try:
            self._embeddings = GoogleGenerativeAIEmbeddings(  # type: ignore[call-arg]
                model=self._settings.GEMINI_EMBEDDING_MODEL,
                google_api_key=SecretStr(self._settings.GEMINI_API_KEY),
            )
            return self._embeddings
        except Exception as exc:
            raise KnowledgeBaseError(f"Failed to initialize Gemini embeddings: {exc}") from exc

    def _get_collection(self, collection_name: str) -> chromadb.Collection:
        """Return a managed ChromaDB collection by name."""
        if collection_name not in self._collections:
            raise KnowledgeBaseError(
                f"Unknown ChromaDB collection: {collection_name!r}",
                details={"collection_name": collection_name},
            )
        return self._collections[collection_name]

    @staticmethod
    def _build_metadata(doc: KnowledgeDocument) -> dict[str, str | int | float | bool]:
        """Construct flat ChromaDB metadata with required tagging fields."""
        metadata: dict[str, str | int | float | bool] = dict(doc.extra_metadata)
        metadata["source"] = doc.source
        metadata["category"] = doc.category
        metadata["updated_at"] = doc.updated_at
        metadata["type"] = doc.doc_type
        return metadata

    @staticmethod
    def _record_to_document(
        doc_id: str,
        content: str,
        metadata: dict[str, Any] | None,
        distance: float | None = None,
    ) -> KnowledgeDocument:
        """Convert a ChromaDB record into a `KnowledgeDocument`."""
        meta = dict(metadata or {})
        source = str(meta.pop("source", "unknown"))
        category = str(meta.pop("category", "general"))
        updated_at = str(meta.pop("updated_at", utc_now_iso()))
        doc_type = str(meta.pop("type", "policy"))
        extra: dict[str, str | int | float | bool] = {
            str(k): v for k, v in meta.items() if isinstance(v, (str, int, float, bool))
        }
        score = round(max(0.0, 1.0 - float(distance)), 4) if distance is not None else None
        return KnowledgeDocument(
            doc_id=doc_id,
            content=content,
            source=source,
            category=category,
            doc_type=doc_type,
            updated_at=updated_at,
            score=score,
            extra_metadata=extra,
        )

    def upsert_documents(self, collection_name: str, documents: list[KnowledgeDocument]) -> int:
        """Embed and upsert documents into the specified collection."""
        if not documents:
            return 0
        collection = self._get_collection(collection_name)
        embeddings = self._get_embeddings()
        texts = [doc.content for doc in documents]
        try:
            vectors = embeddings.embed_documents(texts)
            collection.upsert(
                ids=[doc.doc_id for doc in documents],
                documents=texts,
                metadatas=[self._build_metadata(doc) for doc in documents],  # type: ignore[arg-type]
                embeddings=vectors,  # type: ignore[arg-type]
            )
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to upsert documents into {collection_name!r}: {exc}"
            ) from exc
        return len(documents)

    def seed_initial_knowledge(self) -> int:
        """Idempotently seed `hotel_knowledge` with missing initial documents."""
        collection = self._get_collection(HOTEL_KNOWLEDGE_COLLECTION)
        seed_docs = _default_knowledge_seed()
        existing = collection.get(ids=[doc.doc_id for doc in seed_docs], include=[])
        existing_ids = set(existing.get("ids", []))
        missing = [doc for doc in seed_docs if doc.doc_id not in existing_ids]
        if not missing:
            return 0
        return self.upsert_documents(HOTEL_KNOWLEDGE_COLLECTION, missing)

    def query_collection(
        self,
        collection_name: str,
        query: str,
        *,
        top_k: int = 3,
        where: dict[str, Any] | None = None,
    ) -> list[KnowledgeDocument]:
        """Run semantic similarity search against a collection with optional metadata filters."""
        collection = self._get_collection(collection_name)
        if not query or not query.strip() or top_k <= 0:
            return []
        total = collection.count()
        if total == 0:
            return []

        embeddings = self._get_embeddings()
        try:
            query_vector = embeddings.embed_query(query)
            n_results = min(top_k, total)
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_vector],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            raw = collection.query(**kwargs)
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to query collection {collection_name!r}: {exc}"
            ) from exc

        ids_list = raw.get("ids") or [[]]
        docs_list = raw.get("documents") or [[]]
        metas_list = raw.get("metadatas") or [[]]
        dists_list = raw.get("distances") or [[]]

        results: list[KnowledgeDocument] = []
        for idx, doc_id in enumerate(ids_list[0]):
            content = docs_list[0][idx] if idx < len(docs_list[0]) else ""
            meta = metas_list[0][idx] if idx < len(metas_list[0]) else {}
            dist = dists_list[0][idx] if idx < len(dists_list[0]) else None
            results.append(self._record_to_document(doc_id, content, dict(meta), dist))
        return results

    def get_document(self, collection_name: str, doc_id: str) -> KnowledgeDocument | None:
        """Fetch a single document by ID from the specified collection."""
        collection = self._get_collection(collection_name)
        try:
            raw = collection.get(ids=[doc_id], include=["documents", "metadatas"])
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to get document {doc_id!r} from {collection_name!r}: {exc}"
            ) from exc
        ids = raw.get("ids") or []
        if not ids:
            return None
        docs = raw.get("documents") or [""]
        metas = raw.get("metadatas") or [{}]
        return self._record_to_document(ids[0], docs[0], dict(metas[0] or {}))

    def delete_documents(self, collection_name: str, doc_ids: list[str]) -> None:
        """Delete documents by ID from the specified collection."""
        if not doc_ids:
            return
        collection = self._get_collection(collection_name)
        try:
            collection.delete(ids=doc_ids)
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to delete documents from {collection_name!r}: {exc}"
            ) from exc

    def count(self, collection_name: str) -> int:
        """Return total number of documents stored in a collection."""
        collection = self._get_collection(collection_name)
        try:
            return int(collection.count())
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to count documents in {collection_name!r}: {exc}"
            ) from exc

    def close(self) -> None:
        """Release ChromaDB client references and clear shared system cache."""
        self._collections.clear()
        self._client = None
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
