#!/usr/bin/env python
import json
import os

from crewai import Agent, LLM
from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence import persist
from pydantic import BaseModel, Field

from fraud_detect_flow.crews.fraud_crew.fraud_crew import FraudCrew


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class FraudFlowState(BaseModel):
    customer_id: str = ""
    transaction_data: dict = Field(default_factory=dict)
    model_score: dict = Field(default_factory=dict)
    rule_results: dict = Field(default_factory=dict)
    crew_verdict: dict = Field(default_factory=dict)
    rationale: str = ""
    final_verdict: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------

def lookup_transaction(customer_id: str) -> dict:
    import pandas as pd

    csv_path = os.path.join(os.path.dirname(__file__), "data", "transactions.csv")
    df = pd.read_csv(csv_path, dtype=str)
    matches = df[df["Customer_ID"] == customer_id]

    if matches.empty:
        return {"status": "not_found", "customer_id": customer_id}

    record = matches.iloc[0].where(matches.iloc[0].notna(), "").to_dict()
    for field in ["Age", "Transaction_Amount", "Account_Balance"]:
        if field in record and record[field]:
            try:
                record[field] = float(record[field])
            except ValueError:
                pass
    return record


def score_transaction(record: dict) -> dict:
    import joblib
    import pandas as pd

    models_dir = os.path.join(os.path.dirname(__file__), "models")
    model = joblib.load(os.path.join(models_dir, "best_model.pkl"))

    with open(os.path.join(models_dir, "feature_columns.json")) as f:
        feature_columns = json.load(f)
    with open(os.path.join(models_dir, "model_metrics.json")) as f:
        metrics = json.load(f)

    record_df = pd.DataFrame([record])
    record_df = pd.get_dummies(record_df)
    record_df = record_df.reindex(columns=feature_columns, fill_value=0)

    prediction = int(model.predict(record_df)[0])
    proba = model.predict_proba(record_df)
    risk_score = float(proba[0][1]) if proba.shape[1] == 2 else float(proba[0].max())

    return {
        "predicted_label": prediction,
        "risk_score": round(risk_score, 4),
        "model_verdict": "FRAUD" if prediction == 1 else "APPROVED",
        "model_type": metrics.get("model_type", "RandomForest"),
        "model_accuracy": metrics.get("accuracy"),
        "model_f1_score": metrics.get("f1_score"),
    }


def apply_fraud_rules(record: dict, model_score: dict) -> dict:
    flags: list[str] = []
    amount = float(record.get("Transaction_Amount", 0))
    balance = float(record.get("Account_Balance", 0))
    merchant = str(record.get("Merchant_Category", ""))
    device = str(record.get("Device_Type", ""))
    hour = int(record.get("Transaction_Hour", 12))
    city = str(record.get("City", ""))
    customer_city = str(record.get("Customer_City", ""))
    risk_score = float(model_score.get("risk_score", 0))

    if balance == 0:
        flags.append("ZERO_BALANCE")
    if balance > 0 and amount > (0.8 * balance):
        flags.append("HIGH_AMOUNT_RATIO")
    if merchant.lower() in ("unknown merchant", "unknown", "nan", ""):
        flags.append("UNKNOWN_MERCHANT")
    if 0 <= hour < 5:
        flags.append("UNUSUAL_HOUR")
    if device.lower() in ("nan", "unknown mobile device", "unknown", ""):
        flags.append("UNKNOWN_DEVICE")
    if city and customer_city and city.lower() != customer_city.lower():
        flags.append("LOCATION_MISMATCH")
    if risk_score >= 0.51:
        flags.append("ELEVATED_RISK_SCORE")
    if amount > 100000 and risk_score >= 0.51:
        flags.append("HIGH_VALUE_ELEVATED_RISK")

    flag_count = len(flags)
    if flag_count >= 2 or risk_score >= 0.51:
        rule_verdict = "FRAUD"
    elif risk_score <= 0.30:
        rule_verdict = "APPROVED"
    else:
        rule_verdict = "APPROVED"

    return {
        "flags": flags,
        "flag_count": flag_count,
        "rule_verdict": rule_verdict,
        "risk_level": (
            "LOW" if risk_score <= 0.30
            else "MODERATE" if risk_score <= 0.50
            else "ELEVATED" if risk_score <= 0.75
            else "HIGH"
        ),
    }


# ---------------------------------------------------------------------------
# Flow
# ---------------------------------------------------------------------------

@persist()
class FraudDetectionFlow(Flow[FraudFlowState]):

    @start()
    def gather_transaction_data(self):
        print(f"\n[1/5] Gathering transaction data for {self.state.customer_id}")
        record = lookup_transaction(self.state.customer_id)

        if record.get("status") == "not_found":
            self.state.transaction_data = record
            return

        self.state.transaction_data = record
        self.state.model_score = score_transaction(record)
        print(f"  Risk score: {self.state.model_score['risk_score']}")

    @listen(gather_transaction_data)
    def run_deterministic_rules(self):
        print(f"\n[2/5] Running deterministic rules")
        if self.state.transaction_data.get("status") == "not_found":
            self.state.rule_results = {"rule_verdict": "ERROR"}
            return

        self.state.rule_results = apply_fraud_rules(
            self.state.transaction_data, self.state.model_score
        )
        print(f"  Rule verdict: {self.state.rule_results['rule_verdict']}")
        print(f"  Flags ({self.state.rule_results['flag_count']}): {self.state.rule_results['flags']}")

    @listen(run_deterministic_rules)
    def run_analysis_crew(self):
        print(f"\n[3/5] Running fraud analysis crew")
        if self.state.transaction_data.get("status") == "not_found":
            self.state.crew_verdict = {"verdict": "ERROR", "explanation": "Customer not found"}
            return

        raw = self.state.model_dump()
        result = FraudCrew().crew().kickoff(inputs={
            "transaction_data": json.dumps(raw["transaction_data"], indent=2),
            "model_score": json.dumps(raw["model_score"], indent=2),
        })

        if result.pydantic:
            self.state.crew_verdict = result.pydantic.model_dump()
        else:
            self.state.crew_verdict = json.loads(result.raw) if result.raw else {}

        print(f"  Crew verdict: {self.state.crew_verdict.get('verdict', 'UNKNOWN')}")

    @listen(run_analysis_crew)
    def compare_and_rationalize(self):
        print(f"\n[4/5] Comparing verdicts")
        crew_v = self.state.crew_verdict.get("verdict", "UNKNOWN")
        rule_v = self.state.rule_results.get("rule_verdict", "UNKNOWN")

        if crew_v == rule_v:
            self.state.rationale = f"Both systems agree: {crew_v}. No discrepancy."
            print(f"  {self.state.rationale}")
            return

        print(f"  Disagreement: crew={crew_v}, rules={rule_v}")

        analyst = Agent(
            role="Fraud Decision Analyst",
            goal=(
                "Compare the crew verdict against the rule engine verdict. "
                "Explain the disagreement and recommend the safer final verdict. "
                "If either system flags fraud, recommend FRAUD."
            ),
            backstory=(
                "Senior decision analyst who reconciles AI-based and rule-based "
                "fraud detection outputs. Neither system is perfect: the crew may "
                "over-interpret signals, while rules may miss nuanced patterns."
            ),
            llm=LLM(model="openai/gpt-4o-mini", temperature=0.0),
        )

        raw = self.state.model_dump()
        prompt = (
            f"Transaction: {json.dumps(raw['transaction_data'], indent=2)}\n"
            f"Model Score: {json.dumps(raw['model_score'], indent=2)}\n"
            f"Crew Verdict: {crew_v}\n"
            f"Crew Explanation: {raw['crew_verdict'].get('explanation', 'N/A')}\n"
            f"Rule Verdict: {rule_v}\n"
            f"Flags: {json.dumps(raw['rule_results'].get('flags', []))}\n\n"
            f"Explain the disagreement and recommend FRAUD or APPROVED."
        )
        result = analyst.kickoff(prompt)
        self.state.rationale = result.raw

    @listen(compare_and_rationalize)
    def send_output(self):
        print(f"\n[5/5] Assembling final output")
        crew_v = self.state.crew_verdict.get("verdict", "UNKNOWN")
        rule_v = self.state.rule_results.get("rule_verdict", "UNKNOWN")

        if "FRAUD" in (crew_v, rule_v):
            final = "FRAUD"
        elif "ERROR" in (crew_v, rule_v):
            final = "ERROR"
        else:
            final = "APPROVED"

        raw = self.state.model_dump()
        self.state.final_verdict = {
            "customer_id": self.state.customer_id,
            "final_verdict": final,
            "risk_score": raw["model_score"].get("risk_score", -1),
            "crew_verdict": crew_v,
            "crew_explanation": raw["crew_verdict"].get("explanation", ""),
            "rule_verdict": rule_v,
            "risk_level": raw["rule_results"].get("risk_level", ""),
            "flags": raw["rule_results"].get("flags", []),
            "rationale": self.state.rationale,
        }

        output_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "output", "flow_verdict.json"
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.state.model_dump()["final_verdict"], f, indent=2)

        print(f"\n{'='*50}")
        print(f"VERDICT: {final}")
        print(f"  Crew: {crew_v} | Rules: {rule_v}")
        print(f"  Risk: {self.state.model_score.get('risk_score', 'N/A')}")
        print(f"  Flags: {self.state.rule_results.get('flag_count', 0)}")
        print(f"Output: output/flow_verdict.json")
        print(f"{'='*50}")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def kickoff():
    customer_id = os.environ.get(
        "CUSTOMER_ID", "d56303bd-a099-4650-bfcb-61d047b74e13"
    )
    flow = FraudDetectionFlow()
    flow.kickoff(inputs={"customer_id": customer_id})
    print(json.dumps(flow.state.model_dump()["final_verdict"], indent=2))


def plot():
    FraudDetectionFlow().plot()


if __name__ == "__main__":
    kickoff()
