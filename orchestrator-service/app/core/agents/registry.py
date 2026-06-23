from pydantic import BaseModel


class AgentConfig(BaseModel):
    name: str
    description: str
    system_prompt: str
    tools: list[str] = []
    handoff_targets: list[str] = []


class AgentRegistry:
    _agents: dict[str, AgentConfig] = {}

    @classmethod
    def register_from_template(cls, template: dict):
        cls._agents.clear()
        for agent_cfg in template.get("agents", []):
            config = AgentConfig(**agent_cfg)
            cls._agents[config.name] = config

    @classmethod
    def get_agent(cls, name: str) -> AgentConfig | None:
        return cls._agents.get(name)

    @classmethod
    def get_all_agents(cls) -> dict[str, AgentConfig]:
        return cls._agents.copy()

    @classmethod
    def get_agent_names(cls) -> list[str]:
        return list(cls._agents.keys())
