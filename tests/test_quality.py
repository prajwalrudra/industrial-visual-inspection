from inspectiq.quality import inspection_decision, quality_score, severity_label


def test_quality_score_decreases_with_stronger_evidence() -> None:
    clean = quality_score(0.08, 0.0)
    damaged = quality_score(0.88, 7.5)
    assert clean > damaged
    assert 0 <= damaged <= 100


def test_decision_uses_score_or_area_threshold() -> None:
    assert inspection_decision(0.8, 0.0) == "REJECT"
    assert inspection_decision(0.1, 2.0) == "REJECT"
    assert inspection_decision(0.1, 0.2) == "ACCEPT"


def test_severity_labels_are_ordered() -> None:
    assert severity_label(0.05, 0.0) == "None"
    assert severity_label(0.55, 0.0) == "Medium"
    assert severity_label(0.9, 0.0) == "High"
