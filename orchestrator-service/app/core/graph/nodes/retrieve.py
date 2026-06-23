from app.core.graph.states import OrchestrateState


def _get_graphrag_client():
    from app.clients.graphrag_client import GraphRAGClient
    from app.config.settings import settings
    return GraphRAGClient(settings.graphrag_host, settings.graphrag_grpc_port)


async def retrieve_node(state: OrchestrateState) -> dict:
    client = _get_graphrag_client()

    query = state.get("rewritten_query") or state.get("completed_query", state["query"])
    strategy = state.get("rewrite_strategy", "auto")

    response = await client.retrieve(
        query=query,
        rewrite_strategy=strategy,
        top_k=10,
        enable_graph=True,
        enable_rerank=True,
        session_id=state.get("session_id", ""),
    )

    documents = [
        {
            "doc_id": doc.doc_id,
            "content": doc.content,
            "source": doc.source,
            "score": doc.score,
            "rerank_score": doc.rerank_score,
        }
        for doc in response.documents
    ]

    graph_context = ""
    for doc in documents:
        if doc["source"] == "nebula":
            graph_context += doc["content"] + "\n"

    return {
        "retrieved_documents": documents,
        "graph_context": graph_context,
        "rewritten_query": response.rewritten_query,
    }
