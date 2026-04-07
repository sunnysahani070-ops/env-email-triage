"""
Pydantic models for the OpenEnv Email Triage environment.
Implements the OpenEnv interface with typed Observation, Action, and Reward models.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Union
from enum import Enum


class Priority(str, Enum):
    """Email priority levels."""
    URGENT = "urgent"
    NORMAL = "normal"
    LOW = "low"


class Topic(str, Enum):
    """Email topic categories."""
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class RoutingDestination(str, Enum):
    """Valid routing destinations."""
    SUPPORT = "support"
    BILLING = "billing"
    TECHNICAL = "technical"
    MANAGEMENT = "management"


# =============================================================================
# Action Models
# =============================================================================

class ClassifyPriorityAction(BaseModel):
    """Action to classify an email by priority."""
    action_type: str = Field(default="classify_priority")
    priority: Priority


class ClassifyTopicAction(BaseModel):
    """Action to classify an email by topic."""
    action_type: str = Field(default="classify_topic")
    topic: Topic


class DraftResponseAction(BaseModel):
    """Action to draft a response to an email."""
    action_type: str = Field(default="draft_response")
    response: str


class RouteToAction(BaseModel):
    """Action to route an email to a department."""
    action_type: str = Field(default="route_to")
    destination: RoutingDestination


class MarkDoneAction(BaseModel):
    """Action to mark an email as done."""
    action_type: str = Field(default="mark_done")


# Union type for all possible actions
Action = Union[
    ClassifyPriorityAction,
    ClassifyTopicAction,
    DraftResponseAction,
    RouteToAction,
    MarkDoneAction
]


class ActionInput(BaseModel):
    """Simplified action input from agent (string-based)."""
    action_type: str
    value: Optional[str] = None


# =============================================================================
# Observation Models
# =============================================================================

class EmailMetadata(BaseModel):
    """Metadata for an email."""
    sender: str
    subject: str
    timestamp: str
    has_attachments: bool = False
    previous_emails: int = 0


class Observation(BaseModel):
    """
    Observation returned by the environment.
    Contains all information the agent needs to make a decision.
    """
    current_email: str = Field(..., description="The full email content")
    email_id: int = Field(..., description="Unique identifier for this email")
    email_metadata: EmailMetadata = Field(..., description="Email metadata")
    available_actions: List[str] = Field(..., description="List of valid action types")
    task_description: str = Field(..., description="Current task objective")
    step_number: int = Field(default=0, description="Current step in episode")
    emails_remaining: int = Field(default=0, description="Emails left to process")


# =============================================================================
# Reward Models
# =============================================================================

class RewardBreakdown(BaseModel):
    """Detailed breakdown of reward components."""
    priority_score: float = 0.0
    topic_score: float = 0.0
    response_score: float = 0.0
    routing_score: float = 0.0
    penalty: float = 0.0


class Reward(BaseModel):
    """
    Reward value with optional breakdown for interpretability.
    """
    value: float = Field(..., description="Total reward value")
    breakdown: Optional[RewardBreakdown] = None
    explanation: Optional[str] = None


# =============================================================================
# State Models
# =============================================================================

class EmailResult(BaseModel):
    """Results for a single processed email."""
    email_id: int
    subject: str
    predicted_priority: Optional[str] = None
    predicted_topic: Optional[str] = None
    drafted_response: Optional[str] = None
    routed_to: Optional[str] = None
    correct_priority: Optional[str] = None
    correct_topic: Optional[str] = None


class State(BaseModel):
    """
    Full environment state for serialization and grading.
    """
    task_name: str = Field(..., description="Name of the current task")
    current_email_index: int = Field(default=0, description="Index of current email")
    total_emails: int = Field(default=0, description="Total emails in this episode")
    results: List[EmailResult] = Field(default_factory=list, description="Results for all emails")
    cumulative_reward: float = Field(default=0.0, description="Total accumulated reward")
    step_count: int = Field(default=0, description="Total steps taken")
    done: bool = Field(default=False, description="Whether episode is complete")
    error: Optional[str] = None


# =============================================================================
# Episode Info
# =============================================================================

class EpisodeInfo(BaseModel):
    """Additional info returned at episode end."""
    total_steps: int
    final_score: float
    accuracy: Dict[str, float]
    task_completed: bool
