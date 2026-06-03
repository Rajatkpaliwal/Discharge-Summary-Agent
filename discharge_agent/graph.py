from __future__ import annotations

import json
from typing import Any

from langgraph.graph import END, StateGraph

from .llm import GroqJsonClient
from .models import AgentState, REQUIRED_SECTIONS
from .prompts import FACT_EXTRACTION_PROMPT
from .tools import (
    build_review_flags,
    check_conflicts,
    drug_interaction_lookup,
    heuristic_extract,
    ingest_pdfs,
    missing_fact_set,
    normalize_facts,
    reconcile_medications,
    render_draft,
    source_chunks_from_documents,
    source_text_from_documents,
)


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("act", act_node)
    graph.add_node("assess", assess_node)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "assess")
    graph.add_conditional_edges("assess", _route_after_assess, {"continue": "plan", "end": END})
    return graph.compile()


def run_agent(pdf_paths: list[str], max_steps: int = 12, llm_model: str = "llama-3.3-70b-versatile") -> AgentState:
    app = build_graph()
    initial: AgentState = {
        "pdf_paths": pdf_paths,
        "max_steps": max_steps,
        "step_count": 0,
        "completed_actions": [],
        "done": False,
        "documents": [],
        "facts": {},
        "med_rec": {},
        "conflicts": [],
        "safety_flags": [],
        "review_flags": [],
        "draft_markdown": "",
        "trace": [],
        "tool_errors": [],
        "llm_model": llm_model,
        "use_llm": True,
    }
    return app.invoke(initial)


def plan_node(state: AgentState) -> AgentState:
    step = int(state.get("step_count", 0)) + 1
    max_steps = int(state.get("max_steps", 12))
    facts = state.get("facts", {})
    documents = state.get("documents", [])
    med_rec = state.get("med_rec", {})
    conflicts = state.get("conflicts", [])
    safety_flags = state.get("safety_flags", [])
    review_flags = state.get("review_flags", [])
    completed = set(state.get("completed_actions", []))

    if step > max_steps:
        action = "draft_summary"
        rationale = f"Hard step cap {max_steps} reached; produce a safe draft with available evidence and gaps."
    elif not documents:
        action = "ingest_pdfs"
        rationale = "No documents have been ingested; read PDF text and attempt OCR fallback if needed."
    elif any(doc.get("status") != "ok" for doc in documents) and not facts:
        action = "extract_clinical_facts"
        rationale = "Some documents failed or were empty; extract whatever is available and preserve missing sections."
    elif not facts:
        action = "extract_clinical_facts"
        rationale = "Documents are available; extract required discharge-summary facts with evidence."
    elif "reconcile_medications" not in completed:
        action = "reconcile_medications"
        rationale = "Medication facts exist; compare admission and discharge medication lists."
    elif "check_conflicts" not in completed:
        action = "check_conflicts"
        rationale = "Fact extraction is complete enough to inspect conflict statuses."
    elif "safety_review" not in completed:
        action = "safety_review"
        rationale = "Discharge medication list is available for mocked drug-interaction screening."
    elif "escalate_review_flags" not in completed:
        action = "escalate_review_flags"
        rationale = "Aggregate missing, pending, conflicting, reconciliation, and safety issues for clinician review."
    elif not state.get("draft_markdown"):
        action = "draft_summary"
        rationale = "All review inputs have been collected; render the clinician-review draft."
    else:
        action = "finish"
        rationale = "Draft and trace are complete."

    state["next_action"] = action  # type: ignore[typeddict-item]
    state["step_count"] = step
    state.setdefault("trace", []).append(
        {
            "step": step,
            "rationale": rationale,
            "action": action,  # type: ignore[typeddict-item]
            "inputs": _trace_inputs(state, action),
            "result": {"planned": True},
            "next_decision": "Execute selected action." if action != "finish" else "End graph.",
        }
    )
    return state


def act_node(state: AgentState) -> AgentState:
    action = state.get("next_action", "finish")
    trace = state.setdefault("trace", [])
    current = trace[-1] if trace else None
    result: dict[str, Any]

    try:
        if action == "ingest_pdfs":
            result = ingest_pdfs(state.get("pdf_paths", []))
            state["documents"] = result["documents"]
            state.setdefault("tool_errors", []).extend(result.get("errors", []))
        elif action == "extract_clinical_facts":
            facts, result = _extract_facts(state)
            state["facts"] = facts
        elif action == "reconcile_medications":
            result = reconcile_medications(state.get("facts", {}))
            state["med_rec"] = result
        elif action == "check_conflicts":
            conflicts = check_conflicts(state.get("facts", {}))
            state["conflicts"] = conflicts
            result = {"conflict_count": len(conflicts), "conflicts": conflicts}
        elif action == "safety_review":
            discharge_meds = state.get("med_rec", {}).get("discharge", [])
            flags = drug_interaction_lookup(discharge_meds)
            state["safety_flags"] = flags
            result = {"safety_flag_count": len(flags), "flags": flags}
        elif action == "escalate_review_flags":
            flags = build_review_flags(
                state.get("facts", {}),
                state.get("med_rec", {}),
                state.get("conflicts", []),
                state.get("safety_flags", []),
            )
            flags.extend(_document_review_flags(state.get("documents", [])))
            state["review_flags"] = flags
            result = {"review_flag_count": len(flags), "flags": flags}
        elif action == "draft_summary":
            if not state.get("facts"):
                state["facts"] = missing_fact_set()
            if not state.get("review_flags"):
                state["review_flags"] = build_review_flags(
                    state.get("facts", {}),
                    state.get("med_rec", {}),
                    state.get("conflicts", []),
                    state.get("safety_flags", []),
                )
            state["draft_markdown"] = render_draft(
                state.get("facts", {}),
                state.get("med_rec", {}),
                state.get("review_flags", []),
            )
            result = {"draft_chars": len(state["draft_markdown"])}
        elif action == "finish":
            state["done"] = True
            result = {"finished": True}
        else:
            result = {"error": f"Unknown action {action}"}
            state.setdefault("tool_errors", []).append(result["error"])
    except Exception as exc:
        result = {"error": str(exc), "failed_action": action}
        state.setdefault("tool_errors", []).append(f"{action}: {exc}")
        if action == "extract_clinical_facts":
            state["facts"] = missing_fact_set()
        if action == "draft_summary" and not state.get("draft_markdown"):
            state["draft_markdown"] = render_draft(
                state.get("facts", missing_fact_set()),
                state.get("med_rec", {}),
                state.get("review_flags", []),
            )

    if current is not None:
        current["result"] = _summarize_result(result)
    if action != "finish":
        completed = state.setdefault("completed_actions", [])
        if action not in completed:
            completed.append(action)  # type: ignore[arg-type]
    return state


def assess_node(state: AgentState) -> AgentState:
    trace = state.setdefault("trace", [])
    action = state.get("next_action", "finish")
    if action == "finish":
        state["done"] = True
        if trace:
            trace[-1]["next_decision"] = "Finished."
        return state

    if state.get("step_count", 0) >= state.get("max_steps", 12) and state.get("draft_markdown"):
        state["done"] = True
        if trace:
            trace[-1]["next_decision"] = "Hard cap reached after draft generation; end graph."
        return state

    if state.get("draft_markdown"):
        state["done"] = True
        if trace:
            trace[-1]["next_decision"] = "Draft exists; end graph."
        return state

    if trace:
        trace[-1]["next_decision"] = _next_decision_summary(state)
    return state


def _route_after_assess(state: AgentState) -> str:
    return "end" if state.get("done") else "continue"


def _extract_facts(state: AgentState) -> tuple[dict[str, Any], dict[str, Any]]:
    documents = state.get("documents", [])
    source_text = source_text_from_documents(documents)
    if not source_text.strip():
        return missing_fact_set(), {"mode": "no_source_text", "facts": "all required fields marked missing"}

    client = GroqJsonClient(model=state.get("llm_model", "llama-3.3-70b-versatile"))
    if client.enabled:
        chunks = source_chunks_from_documents(documents)
        facts = missing_fact_set()
        chunk_errors: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            try:
                messages = FACT_EXTRACTION_PROMPT.format_messages(
                    required_sections=", ".join(REQUIRED_SECTIONS),
                    source_text=chunk,
                )
                raw = client.invoke_json(messages)
                facts = _merge_fact_sets(facts, normalize_facts(raw))
            except Exception as exc:
                chunk_errors.append(f"chunk {idx}: {exc}")
        if chunk_errors and all(fact.get("status") == "missing" for fact in facts.values()):
            raise RuntimeError("; ".join(chunk_errors))
        return facts, {
            "mode": "groq_json_chunked",
            "chunk_count": len(chunks),
            "chunk_errors": chunk_errors,
            "fact_statuses": {k: v.get("status") for k, v in facts.items()},
        }

    facts = heuristic_extract(documents)
    return facts, {
        "mode": "heuristic_no_groq_key",
        "warning": "GROQ_API_KEY not set; used OCR heuristics only. Full extraction requires the Groq LLM path.",
        "fact_statuses": {k: v.get("status") for k, v in facts.items()},
    }


def _merge_fact_sets(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    priority = {"missing": 0, "pending": 1, "needs_review": 2, "sourced": 3, "conflict": 4}
    for key, fact in incoming.items():
        current = merged.get(key, {"status": "missing", "value": None, "evidence": []})
        incoming_status = fact.get("status", "missing")
        current_status = current.get("status", "missing")
        if incoming_status == "missing":
            continue
        if current_status == "missing":
            merged[key] = fact
            continue
        if incoming_status == "conflict" or current_status == "conflict":
            merged[key] = _combine_fact_values(current, fact, status="conflict")
            continue
        if isinstance(current.get("value"), list) or isinstance(fact.get("value"), list):
            merged[key] = _combine_fact_values(current, fact, status=max([current_status, incoming_status], key=lambda s: priority.get(s, 0)))
            continue
        if priority.get(incoming_status, 0) > priority.get(current_status, 0):
            merged[key] = fact
    return merged


def _combine_fact_values(current: dict[str, Any], incoming: dict[str, Any], status: str) -> dict[str, Any]:
    values: list[Any] = []
    for value in (current.get("value"), incoming.get("value")):
        if isinstance(value, list):
            values.extend(value)
        elif value not in (None, ""):
            values.append(value)
    unique_values = []
    seen = set()
    for value in values:
        marker = json.dumps(value, sort_keys=True, default=str)
        if marker not in seen:
            unique_values.append(value)
            seen.add(marker)
    return {
        "value": unique_values,
        "status": status,
        "evidence": (current.get("evidence") or []) + (incoming.get("evidence") or []),
        "notes": "; ".join(filter(None, [current.get("notes", ""), incoming.get("notes", "")])),
    }


def _trace_inputs(state: AgentState, action: str) -> dict[str, Any]:
    if action == "ingest_pdfs":
        return {"pdf_paths": state.get("pdf_paths", [])}
    if action == "extract_clinical_facts":
        return {"document_count": len(state.get("documents", []))}
    if action == "reconcile_medications":
        facts = state.get("facts", {})
        return {
            "admission_medication_status": facts.get("admission_medications", {}).get("status"),
            "discharge_medication_status": facts.get("discharge_medications", {}).get("status"),
        }
    if action == "safety_review":
        return {"discharge_medication_count": len(state.get("med_rec", {}).get("discharge", []))}
    if action == "draft_summary":
        return {"review_flag_count": len(state.get("review_flags", []))}
    return {}


def _summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(result, ensure_ascii=True, default=str)
    if len(text) <= 4000:
        return result
    return {"summary": text[:4000] + "...", "truncated": True}


def _next_decision_summary(state: AgentState) -> str:
    if not state.get("facts"):
        return "Need fact extraction."
    if not state.get("med_rec"):
        return "Need medication reconciliation."
    if not state.get("review_flags"):
        return "Need clinician review flag aggregation."
    return "Need draft rendering."


def _document_review_flags(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flags = []
    for doc in documents:
        if doc.get("status") == "ok":
            continue
        reason = "; ".join(doc.get("errors", [])) or "Document could not be read."
        flags.append(
            {
                "severity": "critical",
                "category": "document_ingestion",
                "message": f"{doc.get('path')} was not clinically extractable: {reason}",
            }
        )
    return flags
