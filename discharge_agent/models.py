from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

REQUIRED_SECTIONS = [
    "patient_demographics",
    "admission_date",
    "discharge_date",
    "principal_diagnosis",
    "secondary_diagnoses",
    "hospital_course",
    "procedures",
    "discharge_medications",
    "allergies",
    "follow_up_instructions",
    "pending_results",
    "discharge_condition",
]

ActionName = Literal[
    "ingest_pdfs",
    "extract_clinical_facts",
    "reconcile_medications",
    "check_conflicts",
    "safety_review",
    "escalate_review_flags",
    "draft_summary",
    "finish",
]

class Evidence(TypedDict, total=False):
    document: str
    page: int
    quote: str

class Fact(TypedDict, total=False):
    value: Any
    status: Literal["sourced", "missing", "pending", "conflict", "needs_review"]
    evidence: list[Evidence]
    notes: str

class ExtractedDocument(TypedDict):
    path: str
    status: Literal["ok", "empty", "failed"]
    pages: list[dict[str, Any]]
    errors: list[str]

class ReviewFlag(TypedDict):
    severity: Literal["info", "warning", "critical"]
    category: str
    message: str
    evidence: NotRequired[list[Evidence]]

class TraceStep(TypedDict):
    step: int
    rationale: str
    action: ActionName
    inputs: dict[str, Any]
    result: dict[str, Any]
    next_decision: str

class AgentState(TypedDict, total=False):
    pdf_paths: list[str]
    max_steps: int
    step_count: int
    completed_actions: list[ActionName]
    next_action: ActionName
    done: bool
    documents: list[ExtractedDocument]
    facts: dict[str, Fact]
    med_rec: dict[str, Any]
    conflicts: list[ReviewFlag]
    safety_flags: list[ReviewFlag]
    review_flags: list[ReviewFlag]
    draft_markdown: str
    trace: list[TraceStep]
    tool_errors: list[str]
    llm_model: str
    use_llm: bool