from crewai import Agent, Crew, Process, Task, LLM
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from pydantic import BaseModel, Field


class PreliminaryAnalysis(BaseModel):
    customer_id: str = Field(description="The Customer_ID that was evaluated.")
    transaction_id: str = Field(default="", description="Transaction_ID from the record.")
    transaction_amount: float = Field(default=0.0)
    merchant_category: str = Field(default="")
    transaction_type: str = Field(default="")
    account_balance: float = Field(default=0.0)
    city: str = Field(default="")
    device_type: str = Field(default="")
    risk_score: float = Field(description="Model probability of fraud, 0.0 to 1.0.")
    predicted_label: int = Field(description="Model prediction: 0 = legitimate, 1 = fraud.")
    preliminary_verdict: str = Field(description="FRAUD or APPROVED.")
    reasoning: str = Field(description="Evidence-based reasoning referencing model score and transaction attributes.")


class FraudVerdict(BaseModel):
    customer_id: str = Field(description="The Customer_ID that was evaluated.")
    verdict: str = Field(description="FRAUD or APPROVED.")
    risk_score: float = Field(description="Model probability of fraud, 0.0 to 1.0.")
    explanation: str = Field(description="Two to three sentence plain-English explanation.")
    transaction_id: str = Field(default="")
    transaction_amount: float = Field(default=0.0)
    merchant_category: str = Field(default="")
    transaction_type: str = Field(default="")
    account_balance: float = Field(default=0.0)
    city: str = Field(default="")
    device_type: str = Field(default="")


@CrewBase
class FraudCrew:
    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def fraud_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["fraud_analyst"],  # type: ignore[index]
            tools=[],
            verbose=True,
            max_iter=10,
            llm=LLM(model="openai/gpt-4o-mini", temperature=0.1),
        )

    @agent
    def verdict_validator(self) -> Agent:
        return Agent(
            config=self.agents_config["verdict_validator"],  # type: ignore[index]
            tools=[],
            verbose=True,
            max_iter=10,
            llm=LLM(model="openai/gpt-4o-mini", temperature=0.0),
        )

    @task
    def evaluate_transaction(self) -> Task:
        return Task(
            config=self.tasks_config["evaluate_transaction"],  # type: ignore[index]
            output_pydantic=PreliminaryAnalysis,
        )

    @task
    def validate_verdict(self) -> Task:
        return Task(
            config=self.tasks_config["validate_verdict"],  # type: ignore[index]
            output_pydantic=FraudVerdict,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
