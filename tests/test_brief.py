from datetime import datetime, timezone

import pytest

from scout.brief import Fact, assemble, build_facts, confidence_for, pay_confidence
from scout.models import (
    BriefDraft,
    Count,
    DemandStats,
    InsightDraft,
    MarketAnalysis,
    PayStats,
    RunNotes,
    SearchPlan,
    SkillStats,
)


def analysis(postings_with_pay=40, relevant=100, skills=None):
    return MarketAnalysis(
        demand=DemandStats(
            relevant_postings=relevant, posted_last_7_days=30, posted_last_30_days=relevant,
            distinct_employers=50, top_employers=[Count(name="Acme", postings=5)], top_employers_share=0.05,
            contract_types={"unknown": relevant}, contract_times={"unknown": relevant},
        ),
        pay=PayStats(
            currency="USD", postings_with_pay=postings_with_pay,
            disclosure_rate=postings_with_pay / relevant, estimated_by_adzuna=0,
            converted_from_hourly=0, dropped_unclear=0,
            median=100_000 if postings_with_pay else None,
            p25=90_000 if postings_with_pay >= 2 else None,
            p75=110_000 if postings_with_pay >= 2 else None,
        ),
        skills=SkillStats(postings_read=relevant, top_skills=skills or [Count(name="SQL", postings=60)]),
    )


def run_notes():
    return RunNotes(
        questions=[], search_plan=SearchPlan(title_variants=["Data Analyst"], country="us"), searches=[],
        postings_found=100, postings_analysed=100, assumptions=[], model="fake",
        generated_at=datetime.now(timezone.utc),
    )


@pytest.mark.parametrize("postings, expected", [(9, "Low"), (10, "Medium"), (29, "Medium"), (30, "High")])
def test_confidence_thresholds(postings, expected):
    assert confidence_for(postings) == expected


def test_pay_is_capped_at_medium_when_few_postings_state_it():
    pay = analysis(postings_with_pay=40, relevant=400).pay  # 10% disclose
    assert pay_confidence(pay) == "Medium"


def test_skill_facts_are_never_high_because_snippets_are_cut_off():
    facts = {f.id: f for f in build_facts(analysis())}
    assert facts["skill_1"].postings == 60
    assert facts["skill_1"].confidence == "Medium"


def test_no_pay_means_no_pay_range_fact():
    facts = {f.id for f in build_facts(analysis(postings_with_pay=0))}
    assert "pay_range" not in facts
    assert "pay_disclosure" in facts


def draft(**fields):
    defaults = dict(
        summary="s", insights=[], job_title="Data Analyst", top_skills=["SQL"],
        outlook="Competitive", outlook_reason="r",
    )
    return BriefDraft(**(defaults | fields))


def test_insight_takes_the_confidence_and_count_of_its_weakest_fact():
    facts = [Fact("a", "A", 100, "High"), Fact("b", "B", 5, "Low")]
    brief = assemble(
        draft(insights=[InsightDraft(fact_ids=["a", "b"], finding="x")]),
        facts, analysis(), "Data Analyst", "Austin", run_notes(),
    )
    insight = brief.insights[0]
    assert (insight.confidence, insight.postings, insight.evidence) == ("Low", 5, ["A", "B"])


def test_insights_citing_unknown_facts_are_dropped():
    brief = assemble(
        draft(insights=[InsightDraft(fact_ids=["made_up"], finding="invented")]),
        [Fact("a", "A", 100, "High")], analysis(), "Data Analyst", "Austin", run_notes(),
    )
    assert brief.insights == []
    assert any("invented" in note for note in brief.run_notes.assumptions)


def test_no_salary_band_from_fewer_than_three_paid_postings():
    brief = assemble(draft(), [], analysis(postings_with_pay=2), "Data Analyst", "Austin", run_notes())
    assert brief.recommendations.salary_band is None


def test_skills_the_analysis_did_not_find_are_removed():
    brief = assemble(draft(top_skills=["SQL", "Rust"]), [], analysis(), "Data Analyst", "Austin", run_notes())
    assert brief.recommendations.top_skills == ["SQL"]
