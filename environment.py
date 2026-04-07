"""
Email Triage Environment implementing the OpenEnv interface.

This environment simulates a customer support email triage system where agents must:
- Read incoming emails
- Categorize by priority (urgent/normal/low)
- Categorize by topic (billing/technical/account/general)
- Draft appropriate responses
- Route to correct departments
"""

import copy
from typing import Tuple, Dict, Any, Optional, List
from models import (
    Observation, EmailMetadata, ActionInput, State, EmailResult,
    Reward, RewardBreakdown, Priority, Topic, RoutingDestination
)
from graders import get_grader


# =============================================================================
# Sample Email Dataset
# =============================================================================

EMAIL_TEMPLATES = [
    {
        "subject": "URGENT: Payment system down - losing transactions!",
        "sender": "ops@company.com",
        "content": "Our payment processing system has been down for the last 30 minutes. We're losing approximately $5000 per minute. This is a critical emergency. Please help immediately!",
        "priority": "urgent",
        "topic": "technical",
        "timestamp": "2024-01-15 09:23:00"
    },
    {
        "subject": "Question about my invoice",
        "sender": "customer@example.com",
        "content": "Hi, I received my invoice for this month but I don't understand the line item for 'overage charges'. Can someone explain what this means? Thanks.",
        "priority": "low",
        "topic": "billing",
        "timestamp": "2024-01-15 10:15:00"
    },
    {
        "subject": "Cannot access my account",
        "sender": "user@business.com",
        "content": "I've been trying to log in for the past hour but keep getting an error message saying my credentials are invalid. I haven't changed my password. Please reset my account.",
        "priority": "normal",
        "topic": "account",
        "timestamp": "2024-01-15 11:00:00"
    },
    {
        "subject": "Feature request: Dark mode",
        "sender": "developer@startup.io",
        "content": "Love your product! Would it be possible to add a dark mode option? Many of our team work late nights and would appreciate this feature.",
        "priority": "low",
        "topic": "general",
        "timestamp": "2024-01-15 12:30:00"
    },
    {
        "subject": "CRITICAL: Data breach suspected",
        "sender": "security@enterprise.com",
        "content": "We've detected unusual activity on our account. Multiple login attempts from unknown IP addresses. Need immediate assistance to secure our account and investigate.",
        "priority": "urgent",
        "topic": "account",
        "timestamp": "2024-01-15 13:45:00"
    },
    {
        "subject": "Billing discrepancy",
        "sender": "finance@corp.com",
        "content": "There seems to be an error in our monthly bill. We're being charged for 50 users but we only have 35 active licenses. Can you review and adjust?",
        "priority": "normal",
        "topic": "billing",
        "timestamp": "2024-01-15 14:20:00"
    },
    {
        "subject": "API returning 500 errors",
        "sender": "engineering@techco.com",
        "content": "Our integration has been getting 500 errors from the /api/v2/users endpoint for the last 2 hours. This is blocking our production deployment. Need urgent fix.",
        "priority": "urgent",
        "topic": "technical",
        "timestamp": "2024-01-15 15:00:00"
    },
    {
        "subject": "Thank you for great support!",
        "sender": "happy@customer.com",
        "content": "Just wanted to say thanks for the quick resolution last week. Your team was amazing. Keep up the great work!",
        "priority": "low",
        "topic": "general",
        "timestamp": "2024-01-15 16:00:00"
    },
    {
        "subject": "Need help with integration",
        "sender": "dev@agency.com",
        "content": "We're trying to integrate your API with our client's system. The documentation mentions webhooks but I can't find examples. Can you point me to resources?",
        "priority": "normal",
        "topic": "technical",
        "timestamp": "2024-01-15 16:30:00"
    },
    {
        "subject": "Upgrade plan options",
        "sender": "admin@growing.io",
        "content": "We're outgrowing our current plan. What are the options for upgrading? Need something with more API calls and user seats.",
        "priority": "normal",
        "topic": "billing",
        "timestamp": "2024-01-15 17:00:00"
    },
    {
        "subject": "Password reset not working",
        "sender": "frustrated@user.com",
        "content": "I've clicked the password reset link 5 times and it keeps saying the link is expired. This is very frustrating. Please fix this immediately!",
        "priority": "normal",
        "topic": "account",
        "timestamp": "2024-01-15 17:30:00"
    },
    {
        "subject": "SEVERITY 1: Production outage",
        "sender": "oncall@bigcorp.com",
        "content": "Our entire production environment is down. All services returning errors. This is affecting 100,000+ users. Escalating to highest priority. NEED HELP NOW.",
        "priority": "urgent",
        "topic": "technical",
        "timestamp": "2024-01-15 18:00:00"
    },
    {
        "subject": "Refund request",
        "sender": "unhappy@customer.com",
        "content": "I'd like to request a refund for last month's charge. The service didn't meet our expectations and we've decided to cancel.",
        "priority": "normal",
        "topic": "billing",
        "timestamp": "2024-01-15 18:30:00"
    },
    {
        "subject": "Account merge request",
        "sender": "admin@merged.com",
        "content": "We recently acquired another company and need to merge two accounts. What's the process for this? Have about 200 users to consolidate.",
        "priority": "normal",
        "topic": "account",
        "timestamp": "2024-01-15 19:00:00"
    },
    {
        "subject": "Demo request for enterprise",
        "sender": "procurement@fortune500.com",
        "content": "We're evaluating your product for enterprise deployment. Would like to schedule a demo for our leadership team. Approximately 5000 users potential.",
        "priority": "normal",
        "topic": "general",
        "timestamp": "2024-01-15 19:30:00"
    },
    {
        "subject": "Slow performance on dashboard",
        "sender": "analyst@data.com",
        "content": "The analytics dashboard is taking 30+ seconds to load. This started yesterday. Makes the tool basically unusable. Please investigate.",
        "priority": "normal",
        "topic": "technical",
        "timestamp": "2024-01-15 20:00:00"
    },
    {
        "subject": "Invoice not received",
        "sender": "accounting@business.com",
        "content": "We haven't received our invoice for this month yet. Need it for our records before month-end close. Can you resend?",
        "priority": "low",
        "topic": "billing",
        "timestamp": "2024-01-15 20:30:00"
    },
    {
        "subject": "URGENT: Compliance audit tomorrow",
        "sender": "compliance@regulated.com",
        "content": "We have a compliance audit tomorrow and need export of all user activity logs immediately. This is time-sensitive regulatory requirement.",
        "priority": "urgent",
        "topic": "account",
        "timestamp": "2024-01-15 21:00:00"
    },
    {
        "subject": "Mobile app crashes on startup",
        "sender": "mobile@user.com",
        "content": "The iOS app crashes immediately when I open it. Tried reinstalling twice. Using iPhone 15 Pro with latest iOS. Please fix!",
        "priority": "normal",
        "topic": "technical",
        "timestamp": "2024-01-15 21:30:00"
    },
    {
        "subject": "Partnership opportunity",
        "sender": "partnerships@vendor.com",
        "content": "We'd like to discuss a potential partnership opportunity. Our products seem complementary. Interested in exploring integration possibilities.",
        "priority": "low",
        "topic": "general",
        "timestamp": "2024-01-15 22:00:00"
    }
]


# =============================================================================
# Task Definitions
# =============================================================================

TASK_CONFIGS = {
    "priority_classification": {
        "description": "Classify each email by priority level (urgent, normal, or low).",
        "emails": 10,  # Use first 10 emails
        "required_actions": ["classify_priority"],
        "available_actions": ["classify_priority"]
    },
    "topic_priority_classification": {
        "description": "Classify each email by both topic (billing, technical, account, general) AND priority (urgent, normal, low).",
        "emails": 15,  # Use first 15 emails
        "required_actions": ["classify_priority", "classify_topic"],
        "available_actions": ["classify_priority", "classify_topic"]
    },
    "full_triage": {
        "description": "Complete triage workflow: classify priority, classify topic, draft a response, and route to appropriate department.",
        "emails": 20,  # Use all 20 emails
        "required_actions": ["classify_priority", "classify_topic", "draft_response", "route_to"],
        "available_actions": ["classify_priority", "classify_topic", "draft_response", "route_to", "mark_done"]
    }
}


# =============================================================================
# Environment Class
# =============================================================================

class EmailTriageEnv:
    """
    Email Triage Environment implementing the OpenEnv interface.

    Methods:
        step(action) -> (observation, reward, done, info)
        reset() -> observation
        state() -> state dict
    """

    def __init__(self, task_name: str = "priority_classification"):
        """
        Initialize the environment.

        Args:
            task_name: Name of the task to run. One of:
                - priority_classification (easy)
                - topic_priority_classification (medium)
                - full_triage (hard)
        """
        if task_name not in TASK_CONFIGS:
            raise ValueError(f"Unknown task: {task_name}. Available: {list(TASK_CONFIGS.keys())}")

        self.task_name = task_name
        self.task_config = TASK_CONFIGS[task_name]
        self.emails = EMAIL_TEMPLATES[:self.task_config["emails"]]

        # State tracking
        self.current_email_index = 0
        self.current_step = 0
        self.results: List[EmailResult] = []
        self.current_email_result: Optional[EmailResult] = None
        self.cumulative_reward = 0.0
        self.done = False
        self.error: Optional[str] = None

        # Per-email action tracking
        self.actions_taken_for_current_email: List[str] = []

    def reset(self) -> Observation:
        """
        Reset the environment to initial state.

        Returns:
            Observation: The initial observation
        """
        self.current_email_index = 0
        self.current_step = 0
        self.results = []
        self.cumulative_reward = 0.0
        self.done = False
        self.error = None
        self.actions_taken_for_current_email = []
        self.current_email_result = None

        return self._get_observation()

    def step(self, action: ActionInput) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Execute an action in the environment.

        Args:
            action: The action to execute

        Returns:
            Tuple of (observation, reward, done, info)
        """
        self.current_step += 1

        # Check if episode is already done
        if self.done:
            obs = self._get_observation()
            reward = Reward(value=0.0, explanation="Episode already complete")
            return obs, reward, True, {"error": "Episode already complete"}

        # Validate action
        action_type = action.action_type
        available = self.task_config["available_actions"]

        if action_type not in available and action_type != "mark_done":
            self.error = f"Invalid action type: {action_type}"
            obs = self._get_observation()
            reward = Reward(value=-0.1, explanation=f"Invalid action: {action_type}")
            self.cumulative_reward -= 0.1
            return obs, reward, False, {"error": self.error}

        # Process the action
        reward_value = 0.0
        reward_explanation = ""

        try:
            if action_type == "classify_priority":
                reward_value, reward_explanation = self._handle_classify_priority(action.value)
            elif action_type == "classify_topic":
                reward_value, reward_explanation = self._handle_classify_topic(action.value)
            elif action_type == "draft_response":
                reward_value, reward_explanation = self._handle_draft_response(action.value)
            elif action_type == "route_to":
                reward_value, reward_explanation = self._handle_route_to(action.value)
            elif action_type == "mark_done":
                reward_value, reward_explanation = self._handle_mark_done()
            else:
                reward_value = -0.1
                reward_explanation = f"Unknown action type: {action_type}"

        except Exception as e:
            self.error = str(e)
            reward_value = -0.1
            reward_explanation = f"Error processing action: {e}"

        self.cumulative_reward += reward_value

        # Check if we should move to next email
        required = self.task_config["required_actions"]
        if all(a in self.actions_taken_for_current_email for a in required) or \
           (action_type == "mark_done" and self.current_email_result):
            self._advance_to_next_email()

        # Check if episode is complete
        self.done = self.current_email_index >= len(self.emails)

        obs = self._get_observation()
        reward = Reward(value=round(reward_value, 2), explanation=reward_explanation)

        info = {
            "task_name": self.task_name,
            "step": self.current_step,
            "email_index": self.current_email_index,
            "actions_taken": self.actions_taken_for_current_email.copy()
        }

        return obs, reward, self.done, info

    def state(self) -> Dict[str, Any]:
        """
        Get the current environment state for serialization.

        Returns:
            Dict containing full environment state
        """
        state = State(
            task_name=self.task_name,
            current_email_index=self.current_email_index,
            total_emails=len(self.emails),
            results=self.results,
            cumulative_reward=round(self.cumulative_reward, 2),
            step_count=self.current_step,
            done=self.done,
            error=self.error
        )
        return state.model_dump()

    def get_grader(self):
        """Get the grader function for the current task."""
        return get_grader(self.task_name)

    def close(self):
        """Clean up resources (no-op for this environment)."""
        pass

    # ==========================================================================
    # Internal Methods
    # ==========================================================================

    def _get_observation(self) -> Observation:
        """Construct the current observation."""
        if self.current_email_index >= len(self.emails):
            # Episode complete - return dummy observation
            return Observation(
                current_email="",
                email_id=-1,
                email_metadata=EmailMetadata(
                    sender="",
                    subject="",
                    timestamp=""
                ),
                available_actions=[],
                task_description=self.task_config["description"],
                step_number=self.current_step,
                emails_remaining=0
            )

        email = self.emails[self.current_email_index]

        return Observation(
            current_email=f"From: {email['sender']}\nSubject: {email['subject']}\n\n{email['content']}",
            email_id=self.current_email_index,
            email_metadata=EmailMetadata(
                sender=email["sender"],
                subject=email["subject"],
                timestamp=email["timestamp"]
            ),
            available_actions=self.task_config["available_actions"] + ["mark_done"],
            task_description=self.task_config["description"],
            step_number=self.current_step,
            emails_remaining=len(self.emails) - self.current_email_index
        )

    def _handle_classify_priority(self, value: Optional[str]) -> Tuple[float, str]:
        """Handle priority classification action."""
        if not value or value not in ["urgent", "normal", "low"]:
            return -0.1, f"Invalid priority value: {value}. Must be urgent, normal, or low."

        self.actions_taken_for_current_email.append("classify_priority")

        email = self.emails[self.current_email_index]
        correct = email["priority"]

        if self.current_email_result is None:
            self.current_email_result = EmailResult(
                email_id=self.current_email_index,
                subject=email["subject"],
                correct_priority=correct
            )

        self.current_email_result.predicted_priority = value

        # Reward: correct = +0.15, wrong = 0
        if value == correct:
            return 0.15, f"Correct priority: {value}"
        else:
            # Extra penalty for critical misclassification
            if (correct == "urgent" and value == "low") or (correct == "low" and value == "urgent"):
                return -0.2, f"Critical error: classified {correct} as {value}"
            return 0.0, f"Incorrect priority: predicted {value}, actual {correct}"

    def _handle_classify_topic(self, value: Optional[str]) -> Tuple[float, str]:
        """Handle topic classification action."""
        if not value or value not in ["billing", "technical", "account", "general"]:
            return -0.1, f"Invalid topic value: {value}. Must be billing, technical, account, or general."

        self.actions_taken_for_current_email.append("classify_topic")

        email = self.emails[self.current_email_index]
        correct = email["topic"]

        if self.current_email_result is None:
            self.current_email_result = EmailResult(
                email_id=self.current_email_index,
                subject=email["subject"],
                correct_topic=correct
            )

        self.current_email_result.predicted_topic = value

        # Reward: correct = +0.1, wrong = 0
        if value == correct:
            return 0.1, f"Correct topic: {value}"
        else:
            return 0.0, f"Incorrect topic: predicted {value}, actual {correct}"

    def _handle_draft_response(self, value: Optional[str]) -> Tuple[float, str]:
        """Handle response drafting action."""
        if not value or len(value.strip()) < 10:
            return -0.05, "Response too short. Must be at least 10 characters."

        self.actions_taken_for_current_email.append("draft_response")

        email = self.emails[self.current_email_index]

        if self.current_email_result is None:
            self.current_email_result = EmailResult(
                email_id=self.current_email_index,
                subject=email["subject"]
            )

        self.current_email_result.drafted_response = value

        # Reward based on response quality (simple: length + relevance keywords)
        priority = email["priority"]
        response_lower = value.lower()

        score = 0.1  # Base score for having a response

        # Check for appropriate urgency matching
        if priority == "urgent" and any(w in response_lower for w in ["urgent", "immediately", "asap", "escalat"]):
            score += 0.05
        elif priority == "low" and any(w in response_lower for w in ["thank", "appreciate", "feedback"]):
            score += 0.05

        # Check for helpful content
        if any(w in response_lower for w in ["help", "assist", "solution", "fix", "resolve"]):
            score += 0.05

        return min(0.2, score), f"Response drafted with score {score:.2f}"

    def _handle_route_to(self, value: Optional[str]) -> Tuple[float, str]:
        """Handle routing action."""
        if not value or value not in ["support", "billing", "technical", "management"]:
            return -0.1, f"Invalid routing destination: {value}"

        self.actions_taken_for_current_email.append("route_to")

        email = self.emails[self.current_email_index]
        topic = email["topic"]

        if self.current_email_result is None:
            self.current_email_result = EmailResult(
                email_id=self.current_email_index,
                subject=email["subject"]
            )

        self.current_email_result.routed_to = value

        # Determine correct routing
        topic_to_routing = {
            "billing": "billing",
            "technical": "technical",
            "account": "support",
            "general": "support"
        }
        correct_routing = topic_to_routing.get(topic, "support")

        # Reward: correct = +0.15, wrong = 0
        if value == correct_routing:
            return 0.15, f"Correct routing: {value}"
        else:
            return 0.0, f"Incorrect routing: predicted {value}, expected {correct_routing}"

    def _handle_mark_done(self) -> Tuple[float, str]:
        """Handle mark as done action."""
        required = self.task_config["required_actions"]

        # Check if all required actions have been taken
        missing = [a for a in required if a not in self.actions_taken_for_current_email]

        if missing:
            return -0.05, f"Cannot mark done. Missing actions: {missing}"

        # Move to next email
        self._advance_to_next_email()
        return 0.0, "Email marked as done"

    def _advance_to_next_email(self):
        """Advance to the next email and save results."""
        if self.current_email_result:
            self.results.append(self.current_email_result)

        self.current_email_index += 1
        self.actions_taken_for_current_email = []
        self.current_email_result = None


# Convenience function for creating environment
def make_env(task_name: str = "priority_classification") -> EmailTriageEnv:
    """Create an EmailTriageEnv instance."""
    return EmailTriageEnv(task_name=task_name)
