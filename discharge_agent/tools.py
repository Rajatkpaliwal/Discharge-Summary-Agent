from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from .models import Evidence, Fact, REQUIRED_SECTIONS, ReviewFlag

def ingest_pdfs(pdf_paths: list[str], min_chars_per_pdf: int = 200, min_chars_per_page: int = 40) -> dict[str, Any]:
    documents: list[dict[str, Any]] = []
    errors: list[str] = []
    for raw_path in pdf_paths:
        path = Path(raw_path)
        doc = {"path": str(path), "status": "failed", "pages": [], "errors": []}
        try:
            _verbose(f"[ingest] reading {path}")
            direct_result = _extract_direct_pages(path)
            doc["errors"].extend(direct_result["errors"])
            direct_pages = direct_result["pages"]
            _verbose(f"[ingest] direct extraction pages={len(direct_pages)} chars={sum(len(p.get('text', '')) for p in direct_pages)}")
            weak_pages = [
                page["page"]
                for page in direct_pages
                if len(page.get("text", "").strip()) < min_chars_per_page
            ]
            if not direct_pages:
                weak_pages = list(range(1, direct_result.get("page_count", 0) + 1))

            ocr_result = {"pages": [], "errors": []}
            if weak_pages:
                _verbose(f"[ocr] weak/empty pages needing OCR: {len(weak_pages)}")
                ocr_result = _try_ocr(path, page_numbers=weak_pages)
                doc["errors"].extend(ocr_result["errors"])

            doc["pages"] = _merge_page_text(direct_pages, ocr_result["pages"], min_chars_per_page)
            total_chars = sum(len(p["text"]) for p in doc["pages"])
            if total_chars >= min_chars_per_pdf:
                doc["status"] = "ok"
            else:
                doc["status"] = "empty"
                doc["errors"].append(
                    f"Only {total_chars} extractable characters found after direct extraction and page-level OCR fallback."
                )
        except Exception as exc:
            doc["errors"].append(f"PDF read failed: {exc}")
            errors.append(f"{path}: {exc}")
        documents.append(doc)
    return {"documents": documents, "errors": errors}

def _extract_direct_pages(path: Path) -> dict[str, Any]:
    """Prefer PyMuPDF, then pdfplumber, then pypdf for direct/selectable text."""
    errors: list[str] = []
    for extractor in (_extract_with_pymupdf, _extract_with_pdfplumber, _extract_with_pypdf):
        try:
            result = extractor(path)
        except Exception as exc:
            errors.append(f"{extractor.__name__} failed: {exc}")
            continue
        if result.get("pages"):
            return result
        errors.extend(result.get("errors", []))
    return {"pages": [], "page_count": 0, "errors": errors or ["No direct PDF text extractor was available."]}

def _extract_with_pymupdf(path: Path) -> dict[str, Any]:
    fitz = _optional_import("fitz")
    doc = fitz.open(str(path))
    pages = []
    try:
        for idx, page in enumerate(doc, start=1):
            text = _clean_text(page.get_text("text") or "")
            pages.append({"page": idx, "text": text, "method": "pymupdf", "char_count": len(text)})
        return {"pages": pages, "page_count": len(doc), "errors": []}
    finally:
        doc.close()


def _extract_with_pdfplumber(path: Path) -> dict[str, Any]:
    pdfplumber = _optional_import("pdfplumber")
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = _clean_text(page.extract_text(x_tolerance=1, y_tolerance=3) or "")
            pages.append({"page": idx, "text": text, "method": "pdfplumber", "char_count": len(text)})
        return {"pages": pages, "page_count": len(pdf.pages), "errors": []}


def _extract_with_pypdf(path: Path) -> dict[str, Any]:
    PdfReader = _pdf_reader_class()
    reader = PdfReader(str(path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        pages.append({"page": idx, "text": text, "method": "pypdf", "char_count": len(text)})
    return {"pages": pages, "page_count": len(reader.pages), "errors": []}


def _optional_import(module_name: str):
    try:
        return __import__(module_name)
    except ModuleNotFoundError:
        _add_bundled_site_packages()
        return __import__(module_name)


def _add_bundled_site_packages() -> None:
    bundled = (
        Path.home()
        / ".cache"
        / "codex-runtimes"
        / "codex-primary-runtime"
        / "dependencies"
        / "python"
        / "Lib"
        / "site-packages"
    )
    if bundled.exists() and str(bundled) not in sys.path:
        sys.path.append(str(bundled))


def _pdf_reader_class():
    try:
        from pypdf import PdfReader

        return PdfReader
    except ModuleNotFoundError:
        _add_bundled_site_packages()
        try:
            from pypdf import PdfReader

            return PdfReader
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "pypdf is required for PDF ingestion. Install project requirements or run in the bundled Codex runtime."
            ) from exc


def _try_ocr(path: Path, page_numbers: list[int] | None = None, dpi: int = 300, lang: str = "eng") -> dict[str, Any]:
    errors: list[str] = []
    if shutil.which("tesseract") is None:
        errors.append("OCR fallback skipped: tesseract executable is not on PATH.")
        return {"pages": [], "errors": errors}
    try:
        import pdf2image
        import pytesseract
    except Exception as exc:
        errors.append(f"OCR fallback skipped: optional OCR packages unavailable ({exc}).")
        return {"pages": [], "errors": errors}

    try:
        target_pages = page_numbers or []
        pages = []
        for page_num in target_pages:
            _verbose(f"[ocr] rendering page {page_num}/{target_pages[-1] if target_pages else page_num}")
            images = pdf2image.convert_from_path(
                str(path),
                dpi=dpi,
                first_page=page_num,
                last_page=page_num,
            )
            if not images:
                continue
            image = _preprocess_ocr_image(images[0])
            _verbose(f"[ocr] recognizing page {page_num}")
            text = pytesseract.image_to_string(image, lang=lang, config="--oem 3 --psm 6")
            if text.strip():
                cleaned = _clean_text(text)
                pages.append({"page": page_num, "text": cleaned, "method": "ocr", "char_count": len(cleaned)})
                _verbose(f"[ocr] page {page_num} chars={len(cleaned)}")
            else:
                _verbose(f"[ocr] page {page_num} chars=0")
        return {"pages": pages, "errors": errors}
    except Exception as exc:
        errors.append(f"OCR fallback failed: {exc}")
        return {"pages": [], "errors": errors}


def _preprocess_ocr_image(image: Any) -> Any:
    try:
        from PIL import ImageFilter, ImageOps

        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray)
        gray = gray.filter(ImageFilter.SHARPEN)
        return gray
    except Exception:
        return image


def _merge_page_text(direct_pages: list[dict[str, Any]], ocr_pages: list[dict[str, Any]], min_chars_per_page: int) -> list[dict[str, Any]]:
    direct_by_page = {page["page"]: page for page in direct_pages}
    ocr_by_page = {page["page"]: page for page in ocr_pages}
    all_pages = sorted(set(direct_by_page) | set(ocr_by_page))
    merged = []
    for page_num in all_pages:
        direct = direct_by_page.get(page_num)
        ocr = ocr_by_page.get(page_num)
        if not direct:
            if ocr and ocr.get("text", "").strip():
                merged.append(ocr)
            continue
        direct_text = direct.get("text", "").strip()
        ocr_text = (ocr or {}).get("text", "").strip()
        if len(direct_text) >= min_chars_per_page:
            merged.append(direct)
        elif ocr_text:
            merged.append(ocr)  # type: ignore[arg-type]
        elif direct_text:
            merged.append(direct)
    return merged


def _verbose(message: str) -> None:
    if os.getenv("AGENT_VERBOSE") == "1":
        print(message, flush=True)


def source_text_from_documents(documents: list[dict[str, Any]], max_chars: int = 120000) -> str:
    chunks: list[str] = []
    used = 0
    for doc in documents:
        for page in doc.get("pages", []):
            header = f"\n\n[DOCUMENT: {doc['path']} | PAGE: {page['page']} | METHOD: {page.get('method', 'unknown')}]\n"
            text = page.get("text", "")
            piece = header + text
            if used + len(piece) > max_chars:
                remaining = max_chars - used
                if remaining > len(header) + 100:
                    chunks.append(piece[:remaining])
                return "".join(chunks)
            chunks.append(piece)
            used += len(piece)
    return "".join(chunks)


def source_chunks_from_documents(documents: list[dict[str, Any]], max_chars: int = 18000) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    used = 0
    for doc in documents:
        for page in doc.get("pages", []):
            header = f"\n\n[DOCUMENT: {doc['path']} | PAGE: {page['page']} | METHOD: {page.get('method', 'unknown')}]\n"
            piece = header + page.get("text", "")
            if current and used + len(piece) > max_chars:
                chunks.append("".join(current))
                current = []
                used = 0
            if len(piece) > max_chars:
                chunks.append(piece[:max_chars])
                continue
            current.append(piece)
            used += len(piece)
    if current:
        chunks.append("".join(current))
    return chunks


def missing_fact_set() -> dict[str, Fact]:
    facts: dict[str, Fact] = {}
    for key in REQUIRED_SECTIONS:
        facts[key] = {
            "value": None if key not in {"secondary_diagnoses", "procedures", "discharge_medications", "pending_results"} else [],
            "status": "missing",
            "evidence": [],
            "notes": "No source evidence was available.",
        }
    facts["admission_medications"] = {"value": [], "status": "missing", "evidence": [], "notes": "No source evidence was available."}
    return facts


def normalize_facts(raw: dict[str, Any]) -> dict[str, Fact]:
    facts = missing_fact_set()
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        status = value.get("status", "missing")
        if status not in {"sourced", "missing", "pending", "conflict", "needs_review"}:
            status = "needs_review"
        facts[key] = {
            "value": value.get("value"),
            "status": status,
            "evidence": _normalize_evidence(value.get("evidence", [])),
            "notes": value.get("notes", ""),
        }
    return facts


def heuristic_extract(documents: list[dict[str, Any]]) -> dict[str, Fact]:
    facts = missing_fact_set()
    text = source_text_from_documents(documents)
    if not text.strip():
        return facts
    patterns = {
        "admission_date": r"(?:admission date|admitted on|date of admission)[:\s]+([^\n]+)",
        "discharge_date": r"(?:discharge date|discharged on|date of discharge)[:\s]+([^\n]+)",
        "principal_diagnosis": r"(?:principal diagnosis|primary diagnosis|discharge diagnosis)[:\s]+([^\n]+)",
        "allergies": r"(?:allergies|drug allergies)[:\s]+([^\n]+)",
        "discharge_condition": r"(?:discharge condition|condition at discharge)[:\s]+([^\n]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.I)
        if match:
            quote = match.group(0).strip()[:240]
            facts[key] = {"value": match.group(1).strip(), "status": "sourced", "evidence": [_first_evidence(documents, quote)], "notes": "Heuristic extraction; verify."}

    _apply_ocr_clinical_heuristics(facts, documents, text)

    pending_lines = [line.strip() for line in text.splitlines() if "pending" in line.lower()]
    if pending_lines:
        facts["pending_results"] = {
            "value": pending_lines[:20],
            "status": "pending",
            "evidence": [_first_evidence(documents, pending_lines[0][:240])],
            "notes": "Detected lines containing pending.",
        }
    return facts


def _apply_ocr_clinical_heuristics(facts: dict[str, Fact], documents: list[dict[str, Any]], text: str) -> None:
    lines = [line.strip(" |") for line in text.splitlines() if line.strip(" |")]
    joined = "\n".join(lines)

    if facts["principal_diagnosis"]["status"] == "missing":
        diagnosis_candidates = []
        for line in lines[:40]:
            cleaned = re.sub(r"^\d+\)\s*", "", line).strip()
            if re.fullmatch(r"[A-Z][A-Z /-]{4,80}", cleaned) and any(
                word in cleaned.lower() for word in ("infection", "colitis", "diarr", "thyroid", "fever")
            ):
                diagnosis_candidates.append(cleaned.title())
        if diagnosis_candidates:
            quote = diagnosis_candidates[0]
            facts["principal_diagnosis"] = {
                "value": quote,
                "status": "sourced",
                "evidence": [_first_evidence(documents, quote)],
                "notes": "Heuristic extraction from OCR heading; verify.",
            }

    if facts["hospital_course"]["status"] == "missing":
        course_match = re.search(
            r"COURSE\s+(?:IN|IX)\s+THE\s+HOSPITAL[:\s]+(.{80,1800}?)(?:Hemodynamically stable|Medication Name|Urine culture|Review immediately|$)",
            joined,
            flags=re.I | re.S,
        )
        if course_match:
            value = _clean_text(course_match.group(1))
            quote = "COURSE IN THE HOSPITAL"
            facts["hospital_course"] = {
                "value": value,
                "status": "sourced",
                "evidence": [_first_evidence(documents, quote)],
                "notes": "Heuristic extraction from OCR course section; verify.",
            }

    if facts["discharge_condition"]["status"] == "missing":
        condition_match = re.search(r"Hemodynamically stable", joined, flags=re.I)
        if condition_match:
            quote = condition_match.group(0)
            facts["discharge_condition"] = {
                "value": "Hemodynamically stable",
                "status": "sourced",
                "evidence": [_first_evidence(documents, quote)],
                "notes": "Heuristic extraction; verify.",
            }

    if facts["pending_results"]["status"] == "missing":
        pending = []
        for line in lines:
            if re.search(r"report awaited|sent-?\s*report awaited|pending", line, flags=re.I):
                pending.append(line)
        if pending:
            facts["pending_results"] = {
                "value": pending[:20],
                "status": "pending",
                "evidence": [_first_evidence(documents, pending[0])],
                "notes": "Heuristic extraction of pending/result-awaited lines; verify.",
            }

    if facts["follow_up_instructions"]["status"] == "missing":
        follow_up = [
            line for line in lines if re.search(r"review immediately|review on|follow ?up|case of fever", line, flags=re.I)
        ]
        if follow_up:
            facts["follow_up_instructions"] = {
                "value": follow_up[:20],
                "status": "sourced",
                "evidence": [_first_evidence(documents, follow_up[0])],
                "notes": "Heuristic extraction; verify.",
            }

    admission_meds, discharge_meds = _extract_medication_lines_from_pages(documents)

    if facts["admission_medications"]["status"] == "missing" and admission_meds:
        facts["admission_medications"] = {
            "value": admission_meds[:60],
            "status": "needs_review",
            "evidence": [_first_evidence(documents, admission_meds[0])],
            "notes": "Medication lines were OCR-extracted from inpatient/admission chart pages and require reconciliation.",
        }

    if facts["discharge_medications"]["status"] == "missing":
        meds = discharge_meds or []
        if meds:
            facts["discharge_medications"] = {
                "value": meds[:30],
                "status": "needs_review",
                "evidence": [_first_evidence(documents, meds[0])],
                "notes": "Medication lines were OCR-extracted from discharge advice and require reconciliation.",
            }


def _extract_medication_lines_from_pages(documents: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    discharge: list[str] = []
    admission: list[str] = []
    seen_discharge: set[str] = set()
    seen_admission: set[str] = set()
    drug_pattern = re.compile(
        r"\b(?:TAB|CAP|INJ|SYP|SUSP|IV)\.?\s+[A-Z][A-Z0-9 .+/-]{2,}|"
        r"\b(?:RACIPER|OFLOX|OFLOXACIN|MEROPENEM|LOPERAMIDE|LOPIRAMIDE|ONDANSETRON|METROGYL|PANTOPRAZOLE|PARACETAMOL|LEVOTHYROXINE|THYROXINE)\b[ A-Z0-9.+/-]*",
        flags=re.I,
    )
    for doc in documents:
        for page in doc.get("pages", []):
            page_num = int(page.get("page", 0) or 0)
            page_text = page.get("text", "")
            is_discharge_context = page_num <= 3 or re.search(r"discharged at request|following advice|Medication Name Frequency Duration", page_text, flags=re.I)
            is_chart_context = page_num >= 30 or re.search(r"medication administration|drug chart|nursing|ward", page_text, flags=re.I)
            for raw_line in page_text.splitlines():
                line = _clean_text(raw_line.strip(" |"))
                if len(line) < 4 or not drug_pattern.search(line):
                    continue
                line = re.sub(r"\s{2,}", " ", line)
                if is_discharge_context and line.lower() not in seen_discharge:
                    discharge.append(line)
                    seen_discharge.add(line.lower())
                elif is_chart_context and line.lower() not in seen_admission:
                    admission.append(line)
                    seen_admission.add(line.lower())
    return admission, discharge


def reconcile_medications(facts: dict[str, Fact]) -> dict[str, Any]:
    admission = _med_list(facts.get("admission_medications", {}).get("value"))
    discharge = _med_list(facts.get("discharge_medications", {}).get("value"))
    adm_by_name = {_med_name(m): m for m in admission if _med_name(m)}
    dis_by_name = {_med_name(m): m for m in discharge if _med_name(m)}
    changes = []
    flags: list[ReviewFlag] = []

    for name, med in dis_by_name.items():
        if name not in adm_by_name:
            changes.append({"type": "added", "medication": med, "documented_reason": _reason(med)})
            if not _reason(med):
                flags.append(_med_flag("warning", "Medication added without documented reason.", med))
        elif _dose_sig(adm_by_name[name]) != _dose_sig(med):
            changes.append({"type": "changed", "from": adm_by_name[name], "to": med, "documented_reason": _reason(med)})
            if not _reason(med):
                flags.append(_med_flag("warning", "Medication changed without documented reason.", med))

    for name, med in adm_by_name.items():
        if name not in dis_by_name:
            changes.append({"type": "stopped", "medication": med, "documented_reason": _reason(med)})
            if not _reason(med):
                flags.append(_med_flag("warning", "Admission medication absent from discharge list without documented stop reason.", med))

    if not admission or not discharge:
        flags.append(
            {
                "severity": "critical",
                "category": "medication_reconciliation",
                "message": "Admission or discharge medication list is missing; medication reconciliation is incomplete.",
            }
        )
    return {"admission": admission, "discharge": discharge, "changes": changes, "flags": flags}


def check_conflicts(facts: dict[str, Fact]) -> list[ReviewFlag]:
    conflicts: list[ReviewFlag] = []
    for key, fact in facts.items():
        if fact.get("status") == "conflict":
            conflicts.append(
                {
                    "severity": "critical",
                    "category": "conflicting_information",
                    "message": f"Conflicting source information for {key}; clinician must resolve.",
                    "evidence": fact.get("evidence", []),
                }
            )
    return conflicts


def drug_interaction_lookup(medications: list[Any]) -> list[ReviewFlag]:
    names = {_med_name(m) for m in medications if _med_name(m)}
    rules = [
        ({"warfarin", "ibuprofen"}, "Potential major bleeding risk: warfarin with NSAID."),
        ({"warfarin", "naproxen"}, "Potential major bleeding risk: warfarin with NSAID."),
        ({"lisinopril", "spironolactone"}, "Potential hyperkalemia risk: ACE inhibitor with potassium-sparing diuretic."),
        ({"lisinopril", "potassium"}, "Potential hyperkalemia risk: ACE inhibitor with potassium supplement."),
        ({"sildenafil", "nitroglycerin"}, "Potential severe hypotension risk: PDE5 inhibitor with nitrate."),
        ({"oflox", "ondansetron"}, "Mock warning: fluoroquinolone with ondansetron may increase QT-prolongation risk."),
        ({"ofloxacin", "ondansetron"}, "Mock warning: fluoroquinolone with ondansetron may increase QT-prolongation risk."),
        ({"meropenem", "valproate"}, "Mock warning: carbapenems can reduce valproate exposure and increase seizure risk."),
    ]
    flags = []
    for required, message in rules:
        if required.issubset(names):
            flags.append({"severity": "critical", "category": "drug_interaction", "message": message})
    return flags


def build_review_flags(facts: dict[str, Fact], med_rec: dict[str, Any], conflicts: list[ReviewFlag], safety_flags: list[ReviewFlag]) -> list[ReviewFlag]:
    flags: list[ReviewFlag] = []
    for key in REQUIRED_SECTIONS:
        fact = facts.get(key, {})
        status = fact.get("status", "missing")
        if status in {"missing", "pending", "needs_review"}:
            flags.append(
                {
                    "severity": "warning" if status != "missing" else "critical",
                    "category": "required_field",
                    "message": f"{key} is {status}; clinician review required.",
                    "evidence": fact.get("evidence", []),
                }
            )
    flags.extend(med_rec.get("flags", []))
    flags.extend(conflicts)
    flags.extend(safety_flags)
    return flags


def render_draft(facts: dict[str, Fact], med_rec: dict[str, Any], review_flags: list[ReviewFlag]) -> str:
    def line(key: str) -> str:
        fact = facts.get(key, {"status": "missing", "value": None})
        return _render_value(fact.get("value"), fact.get("status", "missing"))

    sections = [
        "# Discharge Summary Draft - For Clinician Review",
        "",
        "> This is an AI-generated draft. It is not finalized and requires clinician review/sign-off.",
        "",
        "## Patient Demographics",
        line("patient_demographics"),
        "",
        "## Admission & Discharge Dates",
        f"- Admission date: {line('admission_date')}",
        f"- Discharge date: {line('discharge_date')}",
        "",
        "## Diagnoses",
        f"- Principal diagnosis: {line('principal_diagnosis')}",
        f"- Secondary diagnoses: {line('secondary_diagnoses')}",
        "",
        "## Hospital Course",
        line("hospital_course"),
        "",
        "## Procedures",
        line("procedures"),
        "",
        "## Discharge Medications",
        line("discharge_medications"),
        "",
        "### Medication Changes From Admission",
        _render_med_changes(med_rec.get("changes", [])),
        "",
        "## Allergies",
        line("allergies"),
        "",
        "## Follow-Up Instructions",
        line("follow_up_instructions"),
        "",
        "## Pending Results",
        line("pending_results"),
        "",
        "## Discharge Condition",
        line("discharge_condition"),
        "",
        "## Clinician Review Flags",
        _render_flags(review_flags),
    ]
    return "\n".join(sections).strip() + "\n"


def _clean_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\x00", "")).strip()


def _normalize_evidence(raw: Any) -> list[Evidence]:
    evidence = []
    if not isinstance(raw, list):
        return evidence
    for item in raw:
        if isinstance(item, dict):
            evidence.append(
                {
                    "document": str(item.get("document", "")),
                    "page": int(item.get("page", 0) or 0),
                    "quote": str(item.get("quote", ""))[:400],
                }
            )
    return evidence


def _first_evidence(documents: list[dict[str, Any]], quote: str) -> Evidence:
    for doc in documents:
        for page in doc.get("pages", []):
            if quote[:30].lower() in page.get("text", "").lower():
                return {"document": doc["path"], "page": int(page["page"]), "quote": quote}
    return {"document": documents[0]["path"] if documents else "", "page": 0, "quote": quote}


def _med_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in re.split(r";|\n", value) if part.strip()]
    return []


def _med_name(med: Any) -> str:
    if isinstance(med, dict):
        raw = str(med.get("name") or med.get("medication") or med.get("drug") or "")
    else:
        raw = str(med)
    raw = raw.lower()
    raw = re.sub(r"^\s*(tab|cap|inj|syp|susp|iv)\.?\s+", "", raw)
    raw = re.sub(r"\b\d+(\.\d+)?\s*(mg|mcg|g|units?|tabs?|tablets?|caps?)\b", "", raw)
    raw = re.sub(r"[^a-z0-9 ]", " ", raw)
    return re.sub(r"\s+", " ", raw).strip().split(" ")[0] if raw.strip() else ""


def _dose_sig(med: Any) -> str:
    if isinstance(med, dict):
        return json.dumps({k: med.get(k) for k in ("dose", "route", "frequency", "sig")}, sort_keys=True)
    return str(med).lower()


def _reason(med: Any) -> str:
    if isinstance(med, dict):
        return str(med.get("reason") or med.get("change_reason") or "").strip()
    match = re.search(r"(?:because|due to|reason:) ([^.]+)", str(med), flags=re.I)
    return match.group(1).strip() if match else ""


def _med_flag(severity: str, message: str, med: Any) -> ReviewFlag:
    return {
        "severity": severity,  # type: ignore[typeddict-item]
        "category": "medication_reconciliation",
        "message": f"{message} Medication: {med}",
    }


def _render_value(value: Any, status: str) -> str:
    if status == "missing" or value in (None, "", []):
        return "**MISSING - clinician review required.**"
    if status == "pending":
        return f"**PENDING:** {_as_bullets(value)}"
    if status == "conflict":
        return f"**CONFLICT - clinician review required:** {_as_bullets(value)}"
    if status == "needs_review":
        return f"**NEEDS CLINICIAN REVIEW:** {_as_bullets(value)}"
    return _as_bullets(value)


def _as_bullets(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(f"- {json.dumps(item, ensure_ascii=True) if isinstance(item, dict) else item}" for item in value) or "None documented."
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=True)
    return str(value)


def _render_med_changes(changes: list[dict[str, Any]]) -> str:
    if not changes:
        return "**MISSING/NO CHANGES DOCUMENTED - clinician review required.**"
    lines = []
    for change in changes:
        if change["type"] == "changed":
            lines.append(f"- Changed: {change.get('from')} -> {change.get('to')}; reason: {change.get('documented_reason') or 'not documented'}")
        else:
            lines.append(f"- {change['type'].title()}: {change.get('medication')}; reason: {change.get('documented_reason') or 'not documented'}")
    return "\n".join(lines)


def _render_flags(flags: list[ReviewFlag]) -> str:
    if not flags:
        return "No automated review flags found. Clinician review still required."
    return "\n".join(f"- [{flag['severity'].upper()}] {flag['category']}: {flag['message']}" for flag in flags)
