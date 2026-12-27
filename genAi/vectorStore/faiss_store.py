import redis
import numpy as np

from redis.commands.search.field import (
    TextField,
    TagField,
    VectorField
)

from redis.commands.search.query import Query

import numpy as np

from redis.commands.search.index_definition import (
    IndexDefinition,
    IndexType
)

# Redis connection
r = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=False
)

INDEX_NAME = "idx:chunks"


def create_index():

    try:
        r.ft(INDEX_NAME).info()
        print("Redis vector index already exists!")

    except redis.exceptions.ResponseError:

        schema = (

            TextField("content"),

            TagField("source"),

            TextField("chunk_id"),

            TextField("page"),

            TextField("start_time"),
            
            TextField("end_time"),

            VectorField(
                "embedding",
                "FLAT",
                {
                    "TYPE": "FLOAT32",
                    "DIM": 384,
                    "DISTANCE_METRIC": "COSINE"
                }
            )
        )

        r.ft(INDEX_NAME).create_index(
            schema,
            definition=IndexDefinition(
                prefix=["chunk:"],
                index_type=IndexType.HASH
            )
        )

        print("Redis vector index created!")


def save_embeddings(embeddings, chunks, source):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if len(embeddings) != len(chunks):
        raise ValueError("Number of embeddings and chunks must match.")

    if embeddings.shape[1] != 384:
        raise ValueError("Expected 384-dimensional embeddings.")

    create_index()

    # Remove previous records for this source before saving again
    old_keys = list(
        r.scan_iter(match=f"chunk:{source}:*")
    )

    if old_keys:
        r.delete(*old_keys)

    # Save each embedding with its metadata
    for i, (embedding, chunk) in enumerate(
        zip(embeddings, chunks)
    ):

        key = f"chunk:{source}:{i}"

        r.hset(
            key,
            mapping={
                "content": chunk["text"],
                "source": source,
                "chunk_id": str(
                    chunk.get("chunk_id", i)
                ),
                "page": str(
                    chunk.get("page", "")
                ),
                "embedding": embedding.tobytes(),
                "start_time": str(chunk.get("start_time", "")),
                "end_time": str(chunk.get("end_time", ""))
            }
        )

    print(
        f"{source.upper()} embeddings successfully stored in Redis!"
    )


def save_pdf_embeddings(embeddings, chunks):

    save_embeddings(
        embeddings,
        chunks,
        source="pdf"
    )


def save_audio_embeddings(embeddings, chunks):

    save_embeddings(
        embeddings,
        chunks,
        source="audio"
    )



def search_similar_chunks(
    query_embedding,
    top_k=3,
    source="pdf"
):

    # Convert query embedding to float32
    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(-1)

    if query_embedding.shape[0] != 384:
        raise ValueError(
            "Expected a 384-dimensional query embedding."
        )

    # Redis vector similarity query
    query_string = (
        f"(@source:{{{source}}})"
        f"=>[KNN {top_k} @embedding "
        f"$query_vec AS vector_score]"
    )

    query = (
        Query(query_string)
        .return_fields(
            "content",
            "source",
            "chunk_id",
            "page",
            "vector_score",
            "start_time",
            "end_time",
        )
        .sort_by("vector_score")
        .paging(0, top_k)
        .dialect(2)
    )

    # Execute search
    results = r.ft(INDEX_NAME).search(
        query,
        query_params={
            "query_vec": query_embedding.tobytes()
        }
    )

    matched_chunks = []

    for doc in results.docs:

        distance = float(doc.vector_score)

        # Redis cosine distance -> cosine similarity
        similarity = 1 - distance

        matched_chunks.append({

            "text": doc.content,

            "source": doc.source,

            "chunk_id": doc.chunk_id,

            "page": doc.page,

            "start_time": float(doc.start_time),
            
            "end_time": float(doc.end_time),

            "similarity": similarity

        })

    return matched_chunks
