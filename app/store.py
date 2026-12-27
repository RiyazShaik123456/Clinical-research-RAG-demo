"""Chunk storage with metadata filtering. Similarity is calculated in Python (fine for a demo)."""
import os


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / norm if norm else 0.0


class MemoryStore:
    def __init__(self):
        self.items = []

    def add(self, items):
        self.items.extend(items)

    def candidates(self, doc_type):
        return [i for i in self.items if doc_type is None or i["doc_type"] == doc_type]

    def search(self, vector, k=4, doc_type=None):
        scored = [{**i, "score": cosine(vector, i["vector"])} for i in self.candidates(doc_type)]
        return sorted(scored, key=lambda i: i["score"], reverse=True)[:k]


class CosmosStore(MemoryStore):
    def __init__(self):
        from azure.cosmos import CosmosClient, PartitionKey
        client = CosmosClient(os.environ["COSMOS_ENDPOINT"], os.environ["COSMOS_KEY"])
        db = client.create_database_if_not_exists("research")
        self.container = db.create_container_if_not_exists("chunks", PartitionKey(path="/doc_type"))

    def add(self, items):
        for item in items:
            self.container.upsert_item(item)

    def candidates(self, doc_type):
        if doc_type is None:
            return list(self.container.query_items("SELECT * FROM c", enable_cross_partition_query=True))
        return list(self.container.query_items("SELECT * FROM c WHERE c.doc_type = @t",
                    parameters=[{"name": "@t", "value": doc_type}], partition_key=doc_type))


def build_store():
    return CosmosStore() if os.getenv("COSMOS_ENDPOINT") and os.getenv("COSMOS_KEY") else MemoryStore()
