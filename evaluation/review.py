import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, ValidationError, model_validator

from backgrounder.models import StrictModel

CASES_PATH = Path(__file__).with_name("cases.json")


class Check(StrictModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    reference_url: str = Field(min_length=1)


class Case(StrictModel):
    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    assignment: str = Field(min_length=1)
    checks: list[Check] = Field(min_length=1)


class CheckReview(StrictModel):
    id: str = Field(min_length=1)
    verdict: Literal["covered", "partial", "missing"]
    note: str = Field(min_length=1)


class HumanReview(StrictModel):
    case_id: str = Field(min_length=1)
    reviewer_role: str = Field(min_length=1)
    checks: list[CheckReview] = Field(min_length=1)
    reviewed_claims: StrictInt = Field(ge=0)
    unsupported_claims: StrictInt = Field(ge=0)
    reviewed_conflicts: StrictInt = Field(ge=0)
    false_conflicts: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self):
        if self.unsupported_claims > self.reviewed_claims:
            raise ValueError("Unsupported claims cannot exceed reviewed claims.")
        if self.false_conflicts > self.reviewed_conflicts:
            raise ValueError("False conflicts cannot exceed reviewed conflicts.")
        if not self.reviewer_role.strip() or any(not item.note.strip() for item in self.checks):
            raise ValueError("Reviewer role and check notes must not be blank.")
        return self


def load_cases() -> dict[str, Case]:
    data = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = [Case.model_validate(item) for item in data]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be unique.")
    for case in cases:
        if len({item.id for item in case.checks}) != len(case.checks):
            raise ValueError(f"Check IDs must be unique in case {case.id}.")
    return {case.id: case for case in cases}


def review_template(case: Case) -> dict:
    return {
        "case_id": case.id,
        "reviewer_role": "",
        "checks": [{"id": item.id, "verdict": "unreviewed", "note": ""} for item in case.checks],
        "reviewed_claims": None,
        "unsupported_claims": None,
        "reviewed_conflicts": None,
        "false_conflicts": None,
    }


def score_review(case: Case, review: HumanReview) -> dict:
    expected = {item.id for item in case.checks}
    actual = [item.id for item in review.checks]
    if review.case_id != case.id or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Review must contain each check for the selected case exactly once.")
    covered = sum(item.verdict == "covered" for item in review.checks)
    partial = sum(item.verdict == "partial" for item in review.checks)
    return {
        "case_id": case.id,
        "checks": len(expected),
        "covered": covered,
        "partial": partial,
        "missing": len(expected) - covered - partial,
        "covered_fraction": covered / len(expected),
        "reviewed_claims": review.reviewed_claims,
        "unsupported_claims": review.unsupported_claims,
        "unsupported_claim_fraction": (
            review.unsupported_claims / review.reviewed_claims if review.reviewed_claims else None
        ),
        "reviewed_conflicts": review.reviewed_conflicts,
        "false_conflicts": review.false_conflicts,
        "false_conflict_fraction": (
            review.false_conflicts / review.reviewed_conflicts
            if review.reviewed_conflicts
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Review provisional editorial evaluation cases.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    template = subcommands.add_parser("template", help="Print an unfilled review template.")
    template.add_argument("case_id")
    score = subcommands.add_parser("score", help="Score one completed human review JSON file.")
    score.add_argument("review_file", type=Path)
    args = parser.parse_args()
    try:
        cases = load_cases()
        if args.command == "template":
            if args.case_id not in cases:
                raise ValueError(f"Unknown case ID: {args.case_id}")
            output = review_template(cases[args.case_id])
        else:
            review = HumanReview.model_validate_json(
                args.review_file.read_text(encoding="utf-8-sig")
            )
            if review.case_id not in cases:
                raise ValueError(f"Unknown case ID: {review.case_id}")
            output = score_review(cases[review.case_id], review)
        print(json.dumps(output, indent=2))
    except (OSError, ValueError, ValidationError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
