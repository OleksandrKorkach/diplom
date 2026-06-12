from __future__ import annotations

from app.report.model import ScanReport, SubmissionReport


# Weighted sum over per-signal counts/scores. Cohort matches contribute
# their Jaccard score rather than a flat count, so near-full overlap
# outweighs the common-idiom overlap typical of small intro tasks.
WEIGHTS = {
    "leakage": 3.0,
    "cohort_winnowing": 5.0,
    "cohort_ast": 3.0,
    "web": 3.0,
}


def submission_suspicion(report: SubmissionReport) -> float:
    score = 0.0
    score += WEIGHTS["leakage"] * len(report.leakage_hits)
    for m in report.cohort_matches:
        if m.channel == "winnowing":
            score += WEIGHTS["cohort_winnowing"] * m.score
        elif m.channel == "ast":
            score += WEIGHTS["cohort_ast"] * m.score
    score += WEIGHTS["web"] * sum(h.score for h in report.web_hits)
    return score


def rank_submissions(report: ScanReport) -> list[SubmissionReport]:
    return sorted(report.submissions, key=submission_suspicion, reverse=True)
