"""
Programmatic graders for the Email Triage environment.
Each grader returns a score between 0.0 and 1.0.
"""

from typing import Dict, List, Any
from models import State, EmailResult


def grade_priority_task(state: State) -> float:
    """
    Grade the priority classification task.

    Scoring:
    - Each correct priority classification: +1/num_emails
    - Critical error (urgent marked as low): -0.2 per occurrence

    Returns: float between 0.0 and 1.0
    """
    if not state.results:
        return 0.0

    correct = 0
    critical_errors = 0

    for result in state.results:
        if result.predicted_priority and result.correct_priority:
            if result.predicted_priority == result.correct_priority:
                correct += 1
            else:
                # Check for critical error: urgent marked as low or vice versa
                if (result.correct_priority == "urgent" and result.predicted_priority == "low") or \
                   (result.correct_priority == "low" and result.predicted_priority == "urgent"):
                    critical_errors += 1

    base_score = correct / len(state.results)
    penalty = critical_errors * 0.2

    final_score = max(0.0, min(1.0, base_score - penalty))
    return round(final_score, 2)


def grade_topic_priority_task(state: State) -> float:
    """
    Grade the topic + priority classification task.

    Scoring:
    - Priority accuracy: 50% weight
    - Topic accuracy: 50% weight
    - Both must be correct for full points per email

    Returns: float between 0.0 and 1.0
    """
    if not state.results:
        return 0.0

    priority_correct = 0
    topic_correct = 0

    for result in state.results:
        # Check priority
        if result.predicted_priority and result.correct_priority:
            if result.predicted_priority == result.correct_priority:
                priority_correct += 1

        # Check topic
        if result.predicted_topic and result.correct_topic:
            if result.predicted_topic == result.correct_topic:
                topic_correct += 1

    priority_score = priority_correct / len(state.results)
    topic_score = topic_correct / len(state.results)

    # Combined score: both dimensions weighted equally
    final_score = (priority_score * 0.5) + (topic_score * 0.5)
    return round(final_score, 2)


def grade_full_triage_task(state: State) -> float:
    """
    Grade the full triage workflow task.

    Scoring breakdown:
    - Priority accuracy: 30%
    - Topic accuracy: 30%
    - Response quality (non-empty): 20%
    - Routing correctness: 20%

    Critical errors (urgent routed to wrong dept): -0.15 per occurrence

    Returns: float between 0.0 and 1.0
    """
    if not state.results:
        return 0.0

    priority_correct = 0
    topic_correct = 0
    response_valid = 0
    routing_correct = 0
    critical_errors = 0

    for result in state.results:
        # Priority (30%)
        if result.predicted_priority and result.correct_priority:
            if result.predicted_priority == result.correct_priority:
                priority_correct += 1

        # Topic (30%)
        if result.predicted_topic and result.correct_topic:
            if result.predicted_topic == result.correct_topic:
                topic_correct += 1

        # Response quality (20%) - just check non-empty and reasonable length
        if result.drafted_response and len(result.drafted_response.strip()) > 20:
            response_valid += 1

        # Routing correctness (20%)
        if result.routed_to and result.correct_topic:
            # Map topics to correct routing
            topic_to_routing = {
                "billing": "billing",
                "technical": "technical",
                "account": "support",
                "general": "support"
            }
            expected_routing = topic_to_routing.get(result.correct_topic, "support")
            if result.routed_to == expected_routing:
                routing_correct += 1

            # Critical error check
            if result.correct_priority == "urgent" and result.routed_to != expected_routing:
                critical_errors += 1

    # Calculate weighted score
    n = len(state.results)
    priority_score = (priority_correct / n) * 0.30
    topic_score = (topic_correct / n) * 0.30
    response_score = (response_valid / n) * 0.20
    routing_score = (routing_correct / n) * 0.20

    base_score = priority_score + topic_score + response_score + routing_score
    penalty = critical_errors * 0.15

    final_score = max(0.0, min(1.0, base_score - penalty))
    return round(final_score, 2)


# Grader lookup by task name
GRADERS = {
    "priority_classification": grade_priority_task,
    "topic_priority_classification": grade_topic_priority_task,
    "full_triage": grade_full_triage_task,
}


def get_grader(task_name: str):
    """Get the grader function for a given task name."""
    if task_name not in GRADERS:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(GRADERS.keys())}")
    return GRADERS[task_name]
