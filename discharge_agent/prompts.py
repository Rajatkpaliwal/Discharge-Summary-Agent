from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

FACT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract discharge-summary facts from clinical source notes. "
            "Return only valid JSON. Never infer, guess, or normalize away conflicts. "
            "Every non-missing fact must include evidence with document, page, and a short quote. "
            "If a required field is absent, set status to missing. If a result is pending, set status to pending. "
            "If two statements disagree, preserve both values and set status to conflict.",
        ),
        (
            "human",
            "Required keys: {required_sections}\n\n"
            "Return this JSON shape:\n"
            "{{\n"
            '  "patient_demographics": {{"value": "...", "status": "sourced|missing|conflict", "evidence": []}},\n'
            '  "admission_date": {{"value": "...", "status": "sourced|missing|conflict", "evidence": []}},\n'
            '  "discharge_date": {{"value": "...", "status": "sourced|missing|conflict", "evidence": []}},\n'
            '  "principal_diagnosis": {{"value": "...", "status": "sourced|missing|conflict", "evidence": []}},\n'
            '  "secondary_diagnoses": {{"value": [], "status": "sourced|missing|conflict", "evidence": []}},\n'
            '  "hospital_course": {{"value": "...", "status": "sourced|missing", "evidence": []}},\n'
            '  "procedures": {{"value": [], "status": "sourced|missing", "evidence": []}},\n'
            '  "admission_medications": {{"value": [], "status": "sourced|missing", "evidence": []}},\n'
            '  "discharge_medications": {{"value": [], "status": "sourced|missing", "evidence": []}},\n'
            '  "allergies": {{"value": [], "status": "sourced|missing", "evidence": []}},\n'
            '  "follow_up_instructions": {{"value": [], "status": "sourced|missing", "evidence": []}},\n'
            '  "pending_results": {{"value": [], "status": "sourced|pending|missing", "evidence": []}},\n'
            '  "discharge_condition": {{"value": "...", "status": "sourced|missing", "evidence": []}}\n'
            "}}\n\n"
            "Source text:\n{source_text}",
        ),
    ]
)

DRAFT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You draft a discharge summary for clinician review from structured facts. "
            "Do not add clinical content that is not present in the provided facts. "
            "Keep missing, pending, conflicting, and medication-reconciliation issues visible.",
        ),
        (
            "human",
            "Write a concise Markdown discharge-summary draft using only this JSON:\n{payload}",
        ),
    ]
)