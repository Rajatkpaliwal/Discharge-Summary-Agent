from discharge_agent.tools import _merge_page_text, drug_interaction_lookup, reconcile_medications

def test_reconcile_flags_undocumented_changes():
    facts = {
        "admission_medications": {"value": [{"name": "lisinopril", "dose": "10 mg"}], "status": "sourced"},
        "discharge_medications": {"value": [{"name": "lisinopril", "dose": "20 mg"}], "status": "sourced"},
    }

    result = reconcile_medications(facts)

    assert result["changes"][0]["type"] == "changed"
    assert result["flags"]
    assert "without documented reason" in result["flags"][0]["message"]

def test_interaction_lookup_flags_mocked_pair():
    flags = drug_interaction_lookup([{"name": "warfarin"}, {"name": "ibuprofen"}])

    assert flags
    assert flags[0]["severity"] == "critical"

def test_merge_keeps_good_direct_text_and_uses_ocr_for_weak_page():
    direct = [
        {"page": 1, "text": "A complete selectable text page with enough content.", "method": "pymupdf"},
        {"page": 2, "text": "", "method": "pymupdf"},
    ]
    ocr = [{"page": 2, "text": "OCR recovered scanned text.", "method": "ocr"}]

    merged = _merge_page_text(direct, ocr, min_chars_per_page=20)

    assert merged[0]["method"] == "pymupdf"
    assert merged[1]["method"] == "ocr"