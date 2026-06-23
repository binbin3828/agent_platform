from abc import ABC, abstractmethod


class BaseRewriter(ABC):
    @abstractmethod
    async def rewrite(self, query: str) -> list[str]:
        pass
