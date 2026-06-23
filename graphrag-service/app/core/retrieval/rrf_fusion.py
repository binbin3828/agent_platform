class WeightedRRFFusion:
    def __init__(self, k: int = 60, weights: dict[str, float] | None = None):
        self.k = k
        self.weights = weights or {
            "opensearch_vector": 1.0,
            "opensearch_bm25": 0.8,
            "nebula": 0.6,
        }

    def fuse(self, result_lists: list[list[dict]]) -> list[dict]:
        doc_scores: dict[str, float] = {}
        doc_data: dict[str, dict] = {}

        for results in result_lists:
            for rank, doc in enumerate(results, start=1):
                doc_id = doc["doc_id"]
                source = doc.get("source", "default")
                weight = self.weights.get(source, 1.0)

                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                    doc_data[doc_id] = doc
                doc_scores[doc_id] += weight / (self.k + rank)

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, score in sorted_docs:
            doc = doc_data[doc_id].copy()
            doc["rrf_score"] = score
            results.append(doc)

        return results
