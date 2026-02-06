import os
from pydantic import BaseModel, Field
from typing import Any, Optional
from langchain_core.runnables import RunnableConfig


class Configuration(BaseModel):
    """Agent configuration for Groq LLM.
    
    Uses llama-3.3-70b-versatile for all operations.
    Requires GROQ_API_KEY environment variable.
    """

    query_generator_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Model for generating search queries"
    )
    reflection_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Model for analyzing research sufficiency"
    )
    answer_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Model for synthesizing final answer"
    )
    number_of_initial_queries: int = Field(
        default=3,
        description="Initial search queries to generate"
    )
    max_research_loops: int = Field(
        default=2,
        description="Maximum research iterations"
    )

    @classmethod
    def from_runnable_config(cls, config: Optional[RunnableConfig] = None) -> "Configuration":
        """Create Configuration from RunnableConfig or environment."""
        configurable = config.get("configurable", {}) if config else {}
        
        # Get values from environment or config (config takes precedence)
        values = {}
        for name in cls.model_fields.keys():
            env_value = os.environ.get(name.upper())
            config_value = configurable.get(name)
            values[name] = config_value if config_value is not None else env_value
        
        # Filter out None values
        values = {k: v for k, v in values.items() if v is not None}
        return cls(**values)
