import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

OSK_FACTORS = {
    "Oct4": {
        "gene_id": "POU5F1",
        "function": "Master pluripotency transcription factor",
        "cancer_risk_if_prolonged": "high",
        "safe_expression_window_hours": (24, 72),
        "lethality_if_constitutive": "teratoma formation",
    },
    "Sox2": {
        "gene_id": "SOX2",
        "function": "Neural stem cell maintenance + pluripotency",
        "cancer_risk_if_prolonged": "high",
        "safe_expression_window_hours": (24, 72),
        "lethality_if_constitutive": "squamous cell carcinoma risk",
    },
    "Klf4": {
        "gene_id": "KLF4",
        "function": "Pluripotency induction + tumor suppression",
        "cancer_risk_if_prolonged": "moderate",
        "safe_expression_window_hours": (24, 72),
        "lethality_if_constitutive": "context-dependent (oncogene in some tissues)",
    },
}

SAFETY_THRESHOLDS = {
    "max_expression_window_hours": 72,
    "min_expression_window_hours": 24,
    "optimal_expression_hours": 48,
    "max_expression_level": 1.0,
    "target_expression_level": 0.5,
    "degradation_rate_per_hour": 0.05,
    "rejuvenation_efficiency_at_48h": 0.85,
    "cancer_risk_at_72h": 0.15,
    "cancer_risk_at_96h": 0.45,
    "cancer_risk_at_120h": 0.80,
}


@dataclass
class OSKExpressionProfile:
    hours: float
    oct4_level: float
    sox2_level: float
    klf4_level: float
    total_expression: float
    rejuvenation_score: float
    cancer_risk: float
    is_safe: bool
    time_in_window: bool


class OSKExpressionWindow:
    def __init__(self, max_hours: float = 72, target_hours: float = 48):
        self.max_hours = max_hours
        self.target_hours = target_hours
        self.thresholds = SAFETY_THRESHOLDS

    def simulate_expression(self, expression_level: float, duration_hours: float,
                            degradation_rate: float = None) -> OSKExpressionProfile:
        if degradation_rate is None:
            degradation_rate = self.thresholds["degradation_rate_per_hour"]

        peak = min(expression_level, self.thresholds["max_expression_level"])

        oct4 = peak * np.exp(-degradation_rate * 0.8 * duration_hours)
        sox2 = peak * np.exp(-degradation_rate * 1.0 * duration_hours)
        klf4 = peak * np.exp(-degradation_rate * 1.2 * duration_hours)

        total = (oct4 + sox2 + klf4) / 3.0

        rejuvenation = self._compute_rejuvenation(total, duration_hours)
        cancer_risk = self._compute_cancer_risk(duration_hours, total)

        is_safe = (duration_hours <= self.max_hours and
                   cancer_risk < self.thresholds["cancer_risk_at_72h"])
        time_in_window = (self.thresholds["min_expression_window_hours"] <=
                         duration_hours <= self.max_hours)

        return OSKExpressionProfile(
            hours=duration_hours,
            oct4_level=float(oct4),
            sox2_level=float(sox2),
            klf4_level=float(klf4),
            total_expression=float(total),
            rejuvenation_score=float(rejuvenation),
            cancer_risk=float(cancer_risk),
            is_safe=is_safe,
            time_in_window=time_in_window,
        )

    def _compute_rejuvenation(self, expression: float, duration: float) -> float:
        opt_time = self.thresholds["optimal_expression_hours"]
        time_factor = np.exp(-0.5 * ((duration - opt_time) / 20) ** 2)
        expr_factor = np.exp(-0.5 * ((expression - 0.5) / 0.2) ** 2)
        return float(np.clip(time_factor * expr_factor, 0, 1))

    def _compute_cancer_risk(self, duration: float, expression: float) -> float:
        if duration <= 24:
            base_risk = 0.01
        elif duration <= 48:
            base_risk = 0.03
        elif duration <= 72:
            base_risk = self.thresholds["cancer_risk_at_72h"]
        elif duration <= 96:
            base_risk = self.thresholds["cancer_risk_at_96h"]
        else:
            base_risk = self.thresholds["cancer_risk_at_120h"]

        expr_modifier = 1.0 + 0.5 * (expression - 0.5)
        return float(np.clip(base_risk * expr_modifier, 0, 1))

    def score_candidate(self, expression_level: float, duration_hours: float) -> dict:
        profile = self.simulate_expression(expression_level, duration_hours)

        safety_score = 1.0 - profile.cancer_risk
        efficacy_score = profile.rejuvenation_score
        window_compliance = 1.0 if profile.time_in_window else 0.0

        composite = (
            0.40 * safety_score +
            0.35 * efficacy_score +
            0.25 * window_compliance
        )

        return {
            "composite_score": float(np.clip(composite, 0, 1)),
            "safety_score": float(safety_score),
            "efficacy_score": float(efficacy_score),
            "window_compliance": float(window_compliance),
            "profile": profile,
        }

    def constrain_generation(self, candidate, max_duration: float = 72) -> dict:
        expression_level = getattr(candidate, "osk_expression_level", 0.5)
        duration = getattr(candidate, "expression_duration_hours", 48)

        score = self.score_candidate(expression_level, min(duration, max_duration))

        candidate.osk_safety_score = score["safety_score"]
        candidate.osk_efficacy_score = score["efficacy_score"]
        candidate.osk_composite = score["composite_score"]
        candidate.osk_cancer_risk = score["profile"].cancer_risk
        candidate.osk_duration_compliant = score["profile"].time_in_window

        return score


class OSKPenalizedFitness:
    def __init__(self, max_duration: float = 72, penalty_weight: float = 0.3):
        self.window = OSKExpressionWindow(max_hours=max_duration)
        self.penalty_weight = penalty_weight

    def __call__(self, base_fitness: float, expression_level: float,
                 duration_hours: float) -> float:
        score = self.window.score_candidate(expression_level, duration_hours)
        penalty = (1.0 - score["composite_score"]) * self.penalty_weight
        penalized = base_fitness * (1.0 - penalty)
        return float(np.clip(penalized, 0, 1))
