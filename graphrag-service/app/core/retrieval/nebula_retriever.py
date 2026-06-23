import asyncio
from app.config.settings import settings


class NebulaRetriever:
    def __init__(self, pool, space_name: str):
        self.pool = pool
        self.space_name = space_name
        self.max_hops = settings.nebula_max_hops

    async def search_by_entities(self, entities: list[str], top_k: int = 10) -> list[dict]:
        loop = asyncio.get_event_loop()
        results = []

        for entity in entities:
            nquery = (
                f"USE {self.space_name}; "
                f"GO {self.max_hops} STEPS FROM \"{entity}\" OVER * "
                f"YIELD properties($$).name AS name, "
                f"type(edge) AS rel_type, "
                f"properties($$).description AS desc"
            )

            try:
                resp = await loop.run_in_executor(None, self._execute, nquery)
                if resp and resp.is_succeeded():
                    for row in resp.rows():
                        if len(row) >= 2:
                            name = str(row[0].get_sVal()) if row[0].is_string() else str(row[0])
                            rel = str(row[1].get_sVal()) if len(row) > 1 and row[1].is_string() else str(row[1]) if len(row) > 1 else "related"
                            desc = str(row[2].get_sVal()) if len(row) > 2 and row[2].is_string() else ""
                            results.append({
                                "doc_id": f"nebula-{entity}-{name}",
                                "content": f"{entity} --[{rel}]--> {name}: {desc}",
                                "source": "nebula",
                                "score": 1.0 / (1 + len(results)),
                                "metadata": {"entity": entity, "relation": rel},
                            })
            except Exception:
                continue

        return results[:top_k]

    def _execute(self, nquery: str):
        session = self.pool.get_session(settings.nebula_user, settings.nebula_password)
        try:
            resp = session.execute(nquery)
            return resp
        finally:
            session.release()
