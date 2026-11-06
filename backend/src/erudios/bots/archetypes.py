"""
erudios/bots/archetypes.py

Defines the 4 behaviour archetypes, bot configuration dataclasses,
interest generation, and generative probabilistic decision rules.

Rules enforced:
- Relevance is computed ONLY from the bot's hidden interest vector vs the
  document's topic tags (from M2 / corpus topics), NEVER from recommender scores.
- Absolutely NO imports from erudios.db, erudios.recsys, or sqlite3.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class Archetype(StrEnum):
    FOCUSED_DEEP_READER = "focused_deep_reader"
    BROAD_EXPLORER = "broad_explorer"
    SKIMMER = "skimmer"
    DRIFTER = "drifter"


@dataclass
class ArchetypeParams:
    """Behavioral parameters governing click, dwell, and feedback actions."""
    click_beta: float                   # Sensitivity of click probability to relevance
    min_click_prob: float               # Baseline exploratory click probability
    dwell_mean_relevant: float          # Average dwell seconds on relevant documents
    dwell_std_relevant: float           # Dwell std dev on relevant documents
    dwell_mean_irrelevant: float        # Average dwell seconds on irrelevant documents
    dwell_std_irrelevant: float         # Dwell std dev on irrelevant documents
    save_prob_max: float                # Max save probability when relevance = 1.0
    dismiss_prob_max: float             # Max dismiss probability when relevance = 0.0
    rate_prob: float                    # Probability of providing a 1–5 star rating
    sessions_per_day_mean: float        # Average active sessions per day
    peak_hours: list[int]               # Hours with elevated activity probability


ARCHETYPE_PARAMS: dict[Archetype, ArchetypeParams] = {
    Archetype.FOCUSED_DEEP_READER: ArchetypeParams(
        click_beta=4.5,
        min_click_prob=0.04,
        dwell_mean_relevant=160.0,
        dwell_std_relevant=45.0,
        dwell_mean_irrelevant=30.0,
        dwell_std_irrelevant=10.0,
        save_prob_max=0.65,
        dismiss_prob_max=0.25,
        rate_prob=0.50,
        sessions_per_day_mean=1.5,
        peak_hours=[19, 20, 21, 22, 23],
    ),
    Archetype.BROAD_EXPLORER: ArchetypeParams(
        click_beta=2.2,
        min_click_prob=0.18,
        dwell_mean_relevant=70.0,
        dwell_std_relevant=25.0,
        dwell_mean_irrelevant=35.0,
        dwell_std_irrelevant=12.0,
        save_prob_max=0.30,
        dismiss_prob_max=0.15,
        rate_prob=0.30,
        sessions_per_day_mean=2.0,
        peak_hours=[10, 11, 14, 15, 16],
    ),
    Archetype.SKIMMER: ArchetypeParams(
        click_beta=1.8,
        min_click_prob=0.28,
        dwell_mean_relevant=35.0,        # Rarely >= 60s, so few 'read' events
        dwell_std_relevant=12.0,
        dwell_mean_irrelevant=18.0,
        dwell_std_irrelevant=6.0,
        save_prob_max=0.10,
        dismiss_prob_max=0.40,
        rate_prob=0.08,
        sessions_per_day_mean=2.8,
        peak_hours=[8, 9, 12, 13, 17, 18],
    ),
    Archetype.DRIFTER: ArchetypeParams(
        click_beta=3.5,
        min_click_prob=0.08,
        dwell_mean_relevant=120.0,
        dwell_std_relevant=35.0,
        dwell_mean_irrelevant=30.0,
        dwell_std_irrelevant=10.0,
        save_prob_max=0.45,
        dismiss_prob_max=0.25,
        rate_prob=0.40,
        sessions_per_day_mean=1.8,
        peak_hours=[14, 15, 19, 20, 21],
    ),
}


@dataclass
class BotConfig:
    """Full specification for a simulated user account."""
    bot_id: str
    username: str
    password: str
    archetype: Archetype
    level: str
    languages: list[str]
    interests: dict[str, float]         # topic_slug -> weight in [0.0, 1.0]
    onboarding_topics: list[str]
    active_hours: list[float]           # Length 24, sums to 1.0
    # Drifter specific
    drift_day: int | None = None
    drifted_interests: dict[str, float] | None = None
    drifted_onboarding: list[str] | None = None

    def get_current_interests(self, sim_day: int) -> dict[str, float]:
        """Return the active hidden interest vector for the given simulation day."""
        if self.drift_day is not None and sim_day >= self.drift_day and self.drifted_interests:
            return self.drifted_interests
        return self.interests


def compute_relevance(bot_interests: dict[str, float], doc_topics: list[str]) -> float:
    """
    Compute document relevance strictly from the bot's hidden interest vector
    and the document's topic tags (from M2 / corpus metadata).

    Never accesses database scores or recommender model outputs.
    Returns float in [0.0, 1.0].
    """
    if not doc_topics:
        return 0.05  # small residual curiosity baseline
    weights = [bot_interests.get(t, 0.0) for t in doc_topics]
    if not weights:
        return 0.05
    max_w = max(weights)
    avg_w = sum(weights) / len(weights)
    # 70% highest matched topic + 30% average across matched topics
    relevance = 0.7 * max_w + 0.3 * avg_w
    return max(0.0, min(1.0, relevance))


def compute_click_probability(
    relevance: float,
    rank_position: int,
    params: ArchetypeParams,
) -> float:
    """
    Probability of clicking (opening) a document card:
      P(click) = sigmoid(beta * (relevance - 0.45)) * position_bias
    where position_bias = 1 / sqrt(rank_position).
    """
    # Sigmoidal relevance response
    logit = params.click_beta * (relevance - 0.45)
    sig_rel = 1.0 / (1.0 + math.exp(-logit))
    # Mix with archetype baseline curiosity
    base_click = (1.0 - params.min_click_prob) * sig_rel + params.min_click_prob
    # Position bias discount
    position_bias = 1.0 / math.sqrt(max(1, rank_position))
    return max(0.01, min(0.95, base_click * position_bias))


def sample_dwell_time(
    relevance: float,
    params: ArchetypeParams,
    rng: random.Random,
) -> float:
    """
    Sample reading dwell time (seconds) from truncated Gaussian.
    Mean and std interpolate between relevant and irrelevant profiles.
    """
    mean_dwell = relevance * params.dwell_mean_relevant + (1.0 - relevance) * params.dwell_mean_irrelevant
    std_dwell = relevance * params.dwell_std_relevant + (1.0 - relevance) * params.dwell_std_irrelevant
    sample = rng.gauss(mean_dwell, std_dwell)
    return max(5.0, min(300.0, round(sample, 1)))


def sample_actions(
    relevance: float,
    dwell_seconds: float,
    params: ArchetypeParams,
    rng: random.Random,
) -> dict[str, Any]:
    """
    Decide whether to save, dismiss, or rate the document.
    Returns dict: {"save": bool, "dismiss": bool, "rating": int | None}
    """
    # Save decision: increases with relevance and dwell
    save_prob = params.save_prob_max * (relevance ** 1.5)
    if dwell_seconds >= 60.0:
        save_prob *= 1.3
    should_save = rng.random() < min(0.90, save_prob)

    # Dismiss decision: only if not saved, increases when irrelevant
    should_dismiss = False
    if not should_save:
        dismiss_prob = params.dismiss_prob_max * ((1.0 - relevance) ** 2)
        should_dismiss = rng.random() < dismiss_prob

    # Rating decision: conditional on rate_prob, value strongly correlated with relevance
    rating_val: int | None = None
    if rng.random() < params.rate_prob:
        # Expected rating 1 to 5
        # r = 1.0 -> mean 4.8; r = 0.0 -> mean 1.2
        target_score = 1.0 + 3.8 * relevance
        noisy = target_score + rng.gauss(0.0, 0.4)
        rating_val = max(1, min(5, int(round(noisy))))

    return {
        "save": should_save,
        "dismiss": should_dismiss,
        "rating": rating_val,
    }


# Topic Clusters for Bot Profiles
CLUSTER_AI = ["llm", "fine-tuning", "open-models", "embeddings", "llm-agents", "rag", "evals", "prompting", "ai-engineering"]
CLUSTER_BACKEND = ["python", "backend", "apis", "data-engineering", "security"]
CLUSTER_RECSYS = ["recommender-systems", "collaborative-filtering", "benchmarks", "math-cs-foundations"]
CLUSTER_MLOPS = ["mlops", "vector-db", "tool-calling", "llm-apps"]


def create_bot_configs(seed: int = 42) -> list[BotConfig]:
    """
    Create 40 reproducible bot configurations (10 per archetype).
    Uses SEED=42.
    """
    rng = random.Random(seed)
    configs: list[BotConfig] = []

    all_topics = CLUSTER_AI + CLUSTER_BACKEND + CLUSTER_RECSYS + CLUSTER_MLOPS

    def make_hour_dist(peak_hours: list[int]) -> list[float]:
        weights = []
        for h in range(24):
            w = 3.0 if h in peak_hours else 0.5
            weights.append(w)
        total = sum(weights)
        return [w / total for w in weights]

    # 1. 10 Focused Deep Readers
    params_deep = ARCHETYPE_PARAMS[Archetype.FOCUSED_DEEP_READER]
    hour_dist_deep = make_hour_dist(params_deep.peak_hours)
    for i in range(1, 11):
        username = f"sim_deep_{i:02d}"
        core_topic = CLUSTER_AI[(i - 1) % len(CLUSTER_AI)]
        second_topic = CLUSTER_AI[i % len(CLUSTER_AI)]
        interests = {t: 0.02 for t in all_topics}
        interests[core_topic] = round(rng.uniform(0.85, 0.98), 2)
        interests[second_topic] = round(rng.uniform(0.70, 0.85), 2)
        onboard = [core_topic, second_topic]
        configs.append(BotConfig(
            bot_id=username,
            username=username,
            password=f"pass_{username}_secret!",
            archetype=Archetype.FOCUSED_DEEP_READER,
            level=rng.choice(["intermediate", "advanced"]),
            languages=["en"],
            interests=interests,
            onboarding_topics=onboard,
            active_hours=hour_dist_deep,
        ))

    # 2. 10 Broad Explorers
    params_exp = ARCHETYPE_PARAMS[Archetype.BROAD_EXPLORER]
    hour_dist_exp = make_hour_dist(params_exp.peak_hours)
    for i in range(1, 11):
        username = f"sim_explorer_{i:02d}"
        sampled_topics = rng.sample(all_topics, k=7)
        interests = {t: 0.05 for t in all_topics}
        for t in sampled_topics:
            interests[t] = round(rng.uniform(0.40, 0.75), 2)
        onboard = sampled_topics[:4]
        configs.append(BotConfig(
            bot_id=username,
            username=username,
            password=f"pass_{username}_secret!",
            archetype=Archetype.BROAD_EXPLORER,
            level=rng.choice(["beginner", "intermediate"]),
            languages=["en"],
            interests=interests,
            onboarding_topics=onboard,
            active_hours=hour_dist_exp,
        ))

    # 3. 10 Skimmers
    params_skim = ARCHETYPE_PARAMS[Archetype.SKIMMER]
    hour_dist_skim = make_hour_dist(params_skim.peak_hours)
    for i in range(1, 11):
        username = f"sim_skimmer_{i:02d}"
        primary_cluster = rng.choice([CLUSTER_AI, CLUSTER_BACKEND, CLUSTER_MLOPS])
        sample = rng.sample(primary_cluster, k=4)
        interests = {t: 0.08 for t in all_topics}
        for t in sample:
            interests[t] = round(rng.uniform(0.50, 0.80), 2)
        onboard = sample[:3]
        configs.append(BotConfig(
            bot_id=username,
            username=username,
            password=f"pass_{username}_secret!",
            archetype=Archetype.SKIMMER,
            level=rng.choice(["beginner", "intermediate", "advanced"]),
            languages=["en"],
            interests=interests,
            onboarding_topics=onboard,
            active_hours=hour_dist_skim,
        ))

    # 4. 10 Drifters (Drifts at Day 11 from Backend -> AI/LLM)
    params_drift = ARCHETYPE_PARAMS[Archetype.DRIFTER]
    hour_dist_drift = make_hour_dist(params_drift.peak_hours)
    for i in range(1, 11):
        username = f"sim_drifter_{i:02d}"
        # Phase 1 (Days 1–10): Backend/Python engineering focus
        initial_interests = {t: 0.02 for t in all_topics}
        backend_picks = ["python", "backend", "apis", "data-engineering"]
        for t in backend_picks:
            initial_interests[t] = round(rng.uniform(0.80, 0.95), 2)
        initial_onboard = backend_picks[:3]

        # Phase 2 (Days 11–21): Drifts to GenAI & LLM applications
        drifted_interests = {t: 0.02 for t in all_topics}
        ai_picks = ["llm", "rag", "evals", "prompting", "llm-agents"]
        for t in ai_picks:
            drifted_interests[t] = round(rng.uniform(0.85, 0.98), 2)
        drifted_onboard = ai_picks[:3]

        configs.append(BotConfig(
            bot_id=username,
            username=username,
            password=f"pass_{username}_secret!",
            archetype=Archetype.DRIFTER,
            level="intermediate",
            languages=["en"],
            interests=initial_interests,
            onboarding_topics=initial_onboard,
            active_hours=hour_dist_drift,
            drift_day=11,
            drifted_interests=drifted_interests,
            drifted_onboarding=drifted_onboard,
        ))

    return configs
