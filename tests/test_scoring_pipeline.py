"""
Tests for detectors.services.scoring_pipeline — the single source of truth
for composite score, agreement, bbox quality, unknown score, decision
evaluation and version tagging.
"""

import json

import pytest

from detectors.interfaces.classification import DecisionState
from detectors.services.bbox_quality_service import compute_bbox_quality
from detectors.services.capability_registry import build_default_registry
from detectors.services.decision_policy_service import DecisionPolicyService
from detectors.services.scoring_pipeline import ScoringResult, compute_detection_signals

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def hd_frame_shape() -> tuple[int, ...]:
    """Standard 1080p frame shape."""
    return (1080, 1920, 3)


@pytest.fixture()
def good_bbox() -> tuple[int, int, int, int]:
    """Well-centred, medium-sized bbox on an HD frame."""
    return (400, 300, 700, 600)


@pytest.fixture()
def decision_policy() -> DecisionPolicyService:
    return DecisionPolicyService()


@pytest.fixture()
def capability_registry():
    return build_default_registry()


# ---------------------------------------------------------------------------
# Happy path — classification available with full top-k
# ---------------------------------------------------------------------------


def test_happy_path_full_topk(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    """With cls_conf > 0 and top-k available, the score equals cls_conf
    and agreement = min(od, cls)."""
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.8,
        top_k_confidences=[0.8, 0.05, 0.03, 0.02, 0.01],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert isinstance(result, ScoringResult)
    assert result.score == pytest.approx(0.8)  # = cls_conf (species trust)
    assert result.agreement_score == pytest.approx(0.8)  # min(0.9, 0.8)
    assert result.bbox_quality is not None
    assert result.unknown_score is not None
    assert result.decision_state == DecisionState.CONFIRMED
    assert result.policy_version  # non-empty version tag


# ---------------------------------------------------------------------------
# No classification — cls_conf == 0
# ---------------------------------------------------------------------------


def test_no_classification_fallback(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    """When cls_conf == 0, score == od_conf, agreement == od_conf,
    and unknown_score == 1.0 (max uncertainty)."""
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.7,
        species_key="Parus_major",
        cls_conf=0.0,
        top_k_confidences=None,
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.score == pytest.approx(0.7)
    assert result.agreement_score == pytest.approx(0.7)
    assert result.unknown_score == pytest.approx(1.0)
    # No species conf → should NOT be confirmed
    assert result.decision_state != DecisionState.CONFIRMED


# ---------------------------------------------------------------------------
# Single-class fallback — top_k has 1 entry
# ---------------------------------------------------------------------------


def test_single_class_topk_fallback(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    """When top_k_confidences is None but cls_conf > 0,
    the pipeline falls back to [cls_conf] as single-class top-k."""
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.85,
        top_k_confidences=None,  # no top-k provided
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.score == pytest.approx(0.85)  # = cls_conf
    assert result.agreement_score == pytest.approx(0.85)
    # Single-class fallback: unknown_score = 1.0 - cls_conf
    assert result.unknown_score == pytest.approx(1.0 - 0.85)


# ---------------------------------------------------------------------------
# Score formula correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "od_conf, cls_conf, expected_score, expected_agreement",
    [
        # Score = cls_conf when > 0, else od_conf.
        # Agreement = min(od, cls) when cls > 0.
        (0.9, 0.8, 0.8, 0.8),
        (0.5, 0.5, 0.5, 0.5),
        (1.0, 0.6, 0.6, 0.6),
        (0.3, 0.9, 0.9, 0.3),
    ],
)
def test_score_formula(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
    od_conf,
    cls_conf,
    expected_score,
    expected_agreement,
):
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=od_conf,
        species_key="Parus_major",
        cls_conf=cls_conf,
        top_k_confidences=[cls_conf, 0.01],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.score == pytest.approx(expected_score)
    assert result.agreement_score == pytest.approx(expected_agreement)


# ---------------------------------------------------------------------------
# BBox quality is computed correctly
# ---------------------------------------------------------------------------


def test_bbox_quality_matches_direct_call(
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    """The pipeline must produce the same bbox_quality as a direct call
    to compute_bbox_quality."""
    bbox = (100, 100, 500, 500)
    expected_q = compute_bbox_quality(bbox, hd_frame_shape)

    result = compute_detection_signals(
        bbox=bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.8,
        top_k_confidences=[0.8, 0.05],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.bbox_quality == pytest.approx(expected_q)


# ---------------------------------------------------------------------------
# Version tag is non-empty
# ---------------------------------------------------------------------------


def test_version_tag_non_empty(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.8,
        top_k_confidences=[0.8, 0.05],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.policy_version
    assert "+" in result.policy_version or result.policy_version != "none"


def test_policy_enabled_returns_confirmed(
    good_bbox,
    hd_frame_shape,
    decision_policy,
    capability_registry,
):
    """Good signals produce a confirmed decision with no doubt reasons."""
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.8,
        top_k_confidences=[0.8, 0.05, 0.03, 0.02, 0.01],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
    )

    assert result.decision_state == DecisionState.CONFIRMED
    assert result.decision_reasons_json == "[]"


def test_false_alarm_area_sends_a_confirmed_bird_to_review(
    good_bbox, hd_frame_shape, decision_policy, capability_registry
):
    """Same numbers as the happy path; only the spot is different."""
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.8,
        top_k_confidences=[0.8, 0.05, 0.03, 0.02, 0.01],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
        false_alarm_area=True,
    )
    assert result.decision_state == DecisionState.UNCERTAIN
    assert "FALSE_POSITIVE_REGION" in json.loads(result.decision_reasons_json)
    assert result.score == pytest.approx(0.8), "scores stay as they were"


def test_false_alarm_area_is_named_only_where_it_decides(
    good_bbox, hd_frame_shape, decision_policy, capability_registry
):
    result = compute_detection_signals(
        bbox=good_bbox,
        frame_shape=hd_frame_shape,
        od_conf=0.9,
        species_key="Parus_major",
        cls_conf=0.2,
        top_k_confidences=[0.2, 0.1, 0.1, 0.1, 0.1],
        decision_policy=decision_policy,
        capability_registry=capability_registry,
        false_alarm_area=True,
    )
    assert result.decision_state != DecisionState.CONFIRMED
    reasons = json.loads(result.decision_reasons_json)
    assert reasons and "FALSE_POSITIVE_REGION" not in reasons
