import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from evaluation.review import HumanReview, load_cases, review_template, score_review


def test_unfilled_evaluation_template_cannot_be_scored():
    case = load_cases()["apollo-11-mission"]
    with pytest.raises(ValidationError):
        HumanReview.model_validate(review_template(case))


def test_completed_review_reports_coverage_and_sample_error_rates():
    case = load_cases()["apollo-11-mission"]
    review = HumanReview.model_validate(
        {
            "case_id": case.id,
            "reviewer_role": "editor",
            "checks": [
                {"id": case.checks[0].id, "verdict": "covered", "note": "Dates checked."},
                {"id": case.checks[1].id, "verdict": "partial", "note": "Duration missing."},
            ],
            "reviewed_claims": 4,
            "unsupported_claims": 1,
            "reviewed_conflicts": 0,
            "false_conflicts": 0,
        }
    )
    result = score_review(case, review)
    assert result["covered_fraction"] == 0.5
    assert result["partial"] == 1
    assert result["unsupported_claim_fraction"] == 0.25
    assert result["false_conflict_fraction"] is None

    duplicated = review.model_copy(update={"checks": [review.checks[0], review.checks[0]]})
    with pytest.raises(ValueError, match="exactly once"):
        score_review(case, duplicated)


def test_review_rejects_impossible_error_counts():
    with pytest.raises(ValidationError, match="cannot exceed"):
        HumanReview.model_validate(
            {
                "case_id": "apollo-11-mission",
                "reviewer_role": "editor",
                "checks": [{"id": "mission-dates", "verdict": "missing", "note": "Not found."}],
                "reviewed_claims": 1,
                "unsupported_claims": 2,
                "reviewed_conflicts": 0,
                "false_conflicts": 0,
            }
        )


def test_score_command_accepts_a_completed_review_file(tmp_path):
    case = load_cases()["apollo-11-mission"]
    review = {
        "case_id": case.id,
        "reviewer_role": "editor",
        "checks": [
            {"id": check.id, "verdict": "covered", "note": "Checked."} for check in case.checks
        ],
        "reviewed_claims": 2,
        "unsupported_claims": 0,
        "reviewed_conflicts": 0,
        "false_conflicts": 0,
    }
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8-sig")
    result = subprocess.run(
        [sys.executable, "-m", "evaluation.review", "score", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["covered_fraction"] == 1
