"""
PostgreSQL pgvector store implementation.
"""
import json
import logging
import os
import re
from typing import Dict, List, Optional, Any

from .base import BaseVectorStore, VectorEntry, SearchResult

logger = logging.getLogger(__name__)


class PGVectorStore(BaseVectorStore):
    """PostgreSQL with pgvector extension for vector storage."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        database: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.host = host or os.getenv("PGSQL_HOST", "localhost")
        self.port = port or int(os.getenv("PGSQL_PORT", "5432"))
        self.database = database or os.getenv("PGSQL_DB", "cogniforge")
        self.user = user or os.getenv("PGSQL_USERNAME", "postgres")
        self.password = password or os.getenv("PGSQL_PASSWORD", "")

        self._conn = None
        self._cursor = None

    def connect(self) -> None:
        """Connect to PostgreSQL.

        用关键字参数连接，避免密码含 @/# 等字符时 URI 被拆错
        （曾出现 host 被解析成「…#@pgsql」导致 RAG 起不来）。
        """
        try:
            import psycopg2
            from psycopg2.extras import execute_values
            self.psycopg2 = psycopg2
            self.execute_values = execute_values

            self._conn = self.psycopg2.connect(
                host=self.host,
                port=self.port,
                dbname=self.database,
                user=self.user,
                password=self.password,
            )
            self._cursor = self._conn.cursor()
            logger.info(f"Connected to PostgreSQL at {self.host}:{self.port}")

            self._cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._conn.commit()

        except ImportError:
            raise ImportError(
                "psycopg2 is required. Install with: pip install psycopg2-binary"
            )
        except Exception as e:
            logger.error(f"Failed to connect to PostgreSQL: {e}")
            raise

    def disconnect(self) -> None:
        """Disconnect from PostgreSQL."""
        if self._cursor:
            self._cursor.close()
        if self._conn:
            self._conn.close()
        logger.info("Disconnected from PostgreSQL")

    def _rollback_quiet(self) -> None:
        """出错后清掉 aborted 事务，避免共享连接被永久毒化。"""
        if not self._conn:
            return
        try:
            self._conn.rollback()
        except Exception as e:
            logger.warning("Rollback failed: %s", e)

    def create_collection(self, collection_name: str, dimension: int, **kwargs) -> None:
        """Create a collection (table) for vectors."""
        table_name = self._sanitize_table_name(collection_name)
        self._rollback_quiet()

        existing_dim = self.get_dimension(collection_name)
        if existing_dim is not None and existing_dim != dimension:
            logger.warning(
                "Recreating %s: embedding dim %s -> %s",
                table_name,
                existing_dim,
                dimension,
            )
            self.delete_collection(collection_name)

        try:
            self._cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id VARCHAR(64) PRIMARY KEY,
                    text_content TEXT NOT NULL,
                    metadata JSONB DEFAULT '{{}}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    embedding vector({dimension})
                )
                """
            )
            self._conn.commit()
        except Exception as e:
            self._rollback_quiet()
            logger.warning("Could not create table with embedding column: %s", e)
            self._cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id VARCHAR(64) PRIMARY KEY,
                    text_content TEXT NOT NULL,
                    embedding_id INTEGER,
                    metadata JSONB DEFAULT '{{}}',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            try:
                self._cursor.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS embedding vector({dimension})"
                )
                self._conn.commit()
            except Exception as alter_err:
                self._rollback_quiet()
                logger.warning("Could not add vector column: %s", alter_err)
                raise

        # 索引失败不能 rollback，否则会把刚建的表一并撤销
        try:
            self._cursor.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {table_name}_hnsw_idx
                ON {table_name}
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
                """
            )
            self._conn.commit()
        except Exception as e:
            self._rollback_quiet()
            logger.warning(f"Could not create HNSW index: {e}")

    def delete_collection(self, collection_name: str) -> None:
        """Delete a collection (table)."""
        table_name = self._sanitize_table_name(collection_name)
        self._rollback_quiet()
        self._cursor.execute(f"DROP TABLE IF EXISTS {table_name} CASCADE")
        self._conn.commit()

    def insert(self, collection_name: str, entry: VectorEntry) -> str:
        """Insert a single vector entry."""
        results = self.insert_batch(collection_name, [entry])
        return results[0] if results else entry.id

    def insert_batch(self, collection_name: str, entries: List[VectorEntry]) -> List[str]:
        """Insert multiple vector entries."""
        if not entries:
            return []

        table_name = self._sanitize_table_name(collection_name)
        ids = []

        try:
            for entry in entries:
                meta = entry.metadata if isinstance(entry.metadata, dict) else {}
                self._cursor.execute(
                    f"""
                    INSERT INTO {table_name} (id, text_content, metadata, embedding)
                    VALUES (%s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        text_content = EXCLUDED.text_content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (entry.id, entry.text, json.dumps(meta, ensure_ascii=False), entry.vector),
                )
                ids.append(entry.id)

            self._conn.commit()
            return ids
        except Exception:
            self._rollback_quiet()
            raise

    @staticmethod
    def _parse_vector(raw: Any) -> Optional[List[float]]:
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw]
        s = str(raw).strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        if not s:
            return None
        return [float(x) for x in s.split(",")]

    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 5,
        filter_kwargs: Optional[Dict[str, Any]] = None,
        document_ids: Optional[List[str]] = None,
        include_vectors: bool = False,
    ) -> List[SearchResult]:
        """Search for similar vectors."""
        if document_ids is not None and len(document_ids) == 0:
            return []

        table_name = self._sanitize_table_name(collection_name)

        select_cols = "id, text_content, metadata, 1 - (embedding <=> %s::vector) as similarity"
        if include_vectors:
            select_cols += ", embedding"

        query = f"""
            SELECT {select_cols}
            FROM {table_name}
        """

        params: List[Any] = [query_vector]
        filter_conditions: List[str] = []

        if document_ids is not None:
            filter_conditions.append("metadata->>'document_id' = ANY(%s)")
            params.append(list(document_ids))

        if filter_kwargs:
            for key, value in filter_kwargs.items():
                filter_conditions.append("metadata->>%s = %s")
                params.extend([key, str(value)])

        if filter_conditions:
            query += " WHERE " + " AND ".join(filter_conditions)

        query += f"""
            ORDER BY embedding <=> %s::vector
            LIMIT {int(top_k)}
        """
        params.append(query_vector)

        try:
            self._cursor.execute(query, params)
            rows = self._cursor.fetchall()
        except Exception:
            self._rollback_quiet()
            raise

        results = []
        for row in rows:
            vector = None
            if include_vectors and len(row) > 4:
                vector = self._parse_vector(row[4])
            results.append(
                SearchResult(
                    id=row[0],
                    text=row[1],
                    metadata=row[2] or {},
                    score=float(row[3]) if row[3] is not None else 0.0,
                    vector=vector,
                )
            )

        return results

    def keyword_search(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Simple keyword ranking over text_content (ILIKE token hits)."""
        if document_ids is not None and len(document_ids) == 0:
            return []
        q = (query or "").strip()
        if not q:
            return []
        table_name = self._sanitize_table_name(collection_name)
        tokens = [t for t in re.split(r"\s+", q) if t][:8]
        if not tokens:
            tokens = [q]

        # score = sum(1 for each token found); prefer shorter matches via length penalty
        score_expr = " + ".join(
            ["(CASE WHEN text_content ILIKE %s THEN 1 ELSE 0 END)"] * len(tokens)
        )
        sql = f"""
            SELECT id, text_content, metadata,
                   ({score_expr})::float AS kw_score
            FROM {table_name}
        """
        params: List[Any] = [f"%{t}%" for t in tokens]
        filters: List[str] = [f"({score_expr}) > 0"]
        params.extend([f"%{t}%" for t in tokens])
        if document_ids is not None:
            filters.append("metadata->>'document_id' = ANY(%s)")
            params.append(list(document_ids))
        sql += " WHERE " + " AND ".join(filters)
        sql += f" ORDER BY kw_score DESC, char_length(text_content) ASC LIMIT {int(top_k)}"

        try:
            self._cursor.execute(sql, params)
            rows = self._cursor.fetchall()
        except Exception:
            self._rollback_quiet()
            raise

        out: List[SearchResult] = []
        for row in rows:
            score = float(row[3]) if row[3] is not None else 0.0
            # normalize roughly to 0..1
            norm = min(1.0, score / max(len(tokens), 1))
            out.append(
                SearchResult(
                    id=row[0],
                    text=row[1],
                    metadata=row[2] or {},
                    score=norm,
                )
            )
        return out

    def delete(self, collection_name: str, entry_id: str) -> None:
        """Delete an entry by ID."""
        table_name = self._sanitize_table_name(collection_name)
        try:
            self._cursor.execute(f"DELETE FROM {table_name} WHERE id = %s", (entry_id,))
            self._conn.commit()
        except Exception:
            self._rollback_quiet()
            raise

    def get_dimension(self, collection_name: str) -> Optional[int]:
        """Get the dimension of vectors in a collection."""
        table_name = self._sanitize_table_name(collection_name)
        try:
            self._cursor.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attname = 'embedding' "
                "AND attrelid = %s::regclass",
                (table_name,),
            )
            result = self._cursor.fetchone()
            if result and result[0] > 0:
                return result[0] - 4
        except Exception as e:
            self._rollback_quiet()
            logger.warning(f"Could not get dimension: {e}")
        return None

    def _sanitize_table_name(self, name: str) -> str:
        """Sanitize table name to prevent SQL injection."""
        sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', name)
        return f"kb_{sanitized[:50]}"
