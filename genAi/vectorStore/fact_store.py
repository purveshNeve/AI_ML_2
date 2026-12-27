
import json
import numpy as np
import redis

from redis.commands.search.field import (
    TextField,
    TagField,
    NumericField,
    VectorField
)
from redis.commands.search.index_definition import (
    IndexDefinition,
    IndexType
)
from redis.commands.search.query import Query


# -----------------------------------------
# REDIS CONNECTION
# -----------------------------------------

redis_client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=False
)

INDEX_NAME = "idx:facts"
KEY_PREFIX = "fact:"
VECTOR_FIELD = "embedding"
VECTOR_DIM = 384


# -----------------------------------------
# CREATE REDIS SEARCH INDEX
# -----------------------------------------

def create_fact_index():

    schema = (
        TagField("source"),
        TagField("attribute"),
        TextField("subject"),
        TextField("statement"),
        TextField("value"),
        TextField("unit"),
        TextField("condition"),
        TagField("polarity"),
        NumericField("page"),
        NumericField("start_time"),
        NumericField("end_time"),
        VectorField(
            VECTOR_FIELD,
            "FLAT",
            {
                "TYPE": "FLOAT32",
                "DIM": VECTOR_DIM,
                "DISTANCE_METRIC": "COSINE"
            }
        )
    )

    try:
        redis_client.ft(INDEX_NAME).create_index(
            schema,
            definition=IndexDefinition(
                prefix=[KEY_PREFIX],
                index_type=IndexType.HASH
            )
        )
        print("Redis fact index created:", INDEX_NAME)

    except redis.exceptions.ResponseError as error:
        if "Index already exists" in str(error):
            print("Redis fact index already exists:", INDEX_NAME)
        else:
            raise


# -----------------------------------------
# DELETE OLD FACTS OF A SOURCE
# -----------------------------------------

def delete_facts_by_source(source):

    keys_to_delete = []

    for key in redis_client.scan_iter(
        match=f"{KEY_PREFIX}{source}:*"
    ):
        keys_to_delete.append(key)

    if keys_to_delete:
        redis_client.delete(*keys_to_delete)

    print(f"Deleted {len(keys_to_delete)} old {source} facts.")


# -----------------------------------------
# SAVE FACTS
# -----------------------------------------

def save_facts(facts, embeddings, source):

    if len(facts) != len(embeddings):
        raise ValueError(
            "Number of facts and embeddings must be equal."
        )

    if source not in ("pdf", "audio"):
        raise ValueError("Source must be 'pdf' or 'audio'.")

    delete_facts_by_source(source)

    for index, (fact, embedding) in enumerate(
        zip(facts, embeddings)
    ):

        key = f"{KEY_PREFIX}{source}:{index}"

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if embedding.shape != (VECTOR_DIM,):
            raise ValueError(
                f"Expected embedding shape ({VECTOR_DIM},), "
                f"got {embedding.shape}"
            )

        record = {
            "source": source,
            "attribute": str(fact.get("attribute") or ""),
            "subject": str(fact.get("subject") or ""),
            "statement": str(fact.get("statement") or ""),
            "value": str(fact.get("value") or ""),
            "unit": str(fact.get("unit") or ""),
            "condition": str(fact.get("condition") or ""),
            "polarity": str(fact.get("polarity") or "neutral"),
            "page": str(fact.get("page") or ""),
            "start_time": str(
                fact.get("start_time")
                if fact.get("start_time") is not None
                else ""
            ),
            "end_time": str(
                fact.get("end_time")
                if fact.get("end_time") is not None
                else ""
            ),
            VECTOR_FIELD: embedding.tobytes()
        }

        # Redis hashes should not receive empty numeric values
        # for fields indexed as NumericField.
        for numeric_field in ("page", "start_time", "end_time"):
            if record[numeric_field] == "":
                del record[numeric_field]

        redis_client.hset(key, mapping=record)

    print(f"Saved {len(facts)} {source} facts to Redis.")


# -----------------------------------------
# SEARCH SIMILAR FACTS
# -----------------------------------------

def search_similar_facts(
    query_embedding,
    source="audio",
    top_k=5
):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    query_vector = query_embedding.tobytes()

    redis_query = (
        Query(
            f"@source:{{{source}}}=>"
            f"[KNN {top_k} @{VECTOR_FIELD} $vec AS distance]"
        )
        .sort_by("distance")
        .return_fields(
            "source",
            "attribute",
            "subject",
            "statement",
            "value",
            "unit",
            "condition",
            "polarity",
            "page",
            "start_time",
            "end_time",
            "distance"
        )
        .paging(0, top_k)
        .dialect(2)
    )

    results = redis_client.ft(INDEX_NAME).search(
        redis_query,
        query_params={"vec": query_vector}
    )

    matches = []

    for document in results.docs:

        distance = float(document.distance)

        matches.append({
            "source": document.source,
            "attribute": document.attribute,
            "subject": document.subject,
            "statement": document.statement,
            "value": document.value,
            "unit": document.unit,
            "condition": document.condition,
            "polarity": document.polarity,
            "page": getattr(document, "page", None),
            "start_time": getattr(document, "start_time", None),
            "end_time": getattr(document, "end_time", None),
            "similarity": 1.0 - distance
        })

    return matches


# -----------------------------------------
# VIEW STORED FACTS
# -----------------------------------------

def get_all_facts(source=None):

    pattern = (
        f"{KEY_PREFIX}{source}:*"
        if source
        else f"{KEY_PREFIX}*"
    )

    facts = []

    for key in redis_client.scan_iter(match=pattern):

        record = redis_client.hgetall(key)

        decoded = {
            field.decode(): (
                value.decode()
                if field != VECTOR_FIELD.encode()
                else "<embedding stored>"
            )
            for field, value in record.items()
        }

        facts.append(decoded)

    return facts
