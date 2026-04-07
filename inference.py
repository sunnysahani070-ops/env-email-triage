"""
Baseline inference script for the Email Triage environment.

This script uses the OpenAI client to evaluate a model within the environment.
It reads API credentials from environment variables and produces reproducible scores.

Output format (exactly as specified):
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> rewards=<r1,r2,...,rn>
"""

import os
import sys
import re
from typing import List, Optional, Tuple

from openai import OpenAI

from environment import EmailTriageEnv, make_env
from models import ActionInput


# =============================================================================
# Environment Variables (as per submission guidelines)
# =============================================================================

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# Initialize OpenAI client
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)


# =============================================================================
# Task Prompts
# =============================================================================

SYSTEM_PROMPT = """You are an email triage assistant for a customer support team.
Your job is to classify incoming emails by:
1. Priority: urgent, normal, or low
2. Topic: billing, technical, account, or general
3. Draft appropriate responses
4. Route to the correct department: support, billing, technical, or management

Be accurate - urgent issues should never be marked as low priority."""


def get_task_prompt(task_name: str, email_content: str, available_actions: List[str]) -> str:
    """Generate a prompt for the given task and email."""

    if task_name == "priority_classification":
        return f"""Classify the following email by priority (urgent, normal, or low).

Email:
{email_content}

Respond with exactly one word: urgent, normal, or low."""

    elif task_name == "topic_priority_classification":
        return f"""Classify the following email by both topic and priority.

Topics: billing, technical, account, general
Priorities: urgent, normal, low

Email:
{email_content}

Respond in this exact format:
topic: <topic>
priority: <priority>"""

    elif task_name == "full_triage":
        return f"""Complete a full triage of the following email.

Topics: billing, technical, account, general
Priorities: urgent, normal, low
Departments: support, billing, technical, management

Email:
{email_content}

Respond in this exact format:
topic: <topic>
priority: <priority>
response: <draft a brief professional response>
route_to: <department>"""

    return f"""Process this email:
{email_content}

Available actions: {available_actions}"""


# =============================================================================
# Action Parsing
# =============================================================================

def parse_llm_response(task_name: str, response: str) -> List[ActionInput]:
    """Parse LLM response into action(s)."""

    actions = []
    response = response.strip()

    if task_name == "priority_classification":
        # Extract priority from response
        priority_match = re.search(r'\b(urgent|normal|low)\b', response.lower())
        if priority_match:
            actions.append(ActionInput(action_type="classify_priority", value=priority_match.group(1)))

    elif task_name == "topic_priority_classification":
        # Extract topic
        topic_match = re.search(r'topic:\s*(billing|technical|account|general)', response.lower())
        if topic_match:
            actions.append(ActionInput(action_type="classify_topic", value=topic_match.group(1)))

        # Extract priority
        priority_match = re.search(r'priority:\s*(urgent|normal|low)', response.lower())
        if priority_match:
            actions.append(ActionInput(action_type="classify_priority", value=priority_match.group(1)))

    elif task_name == "full_triage":
        # Extract topic
        topic_match = re.search(r'topic:\s*(billing|technical|account|general)', response.lower())
        if topic_match:
            actions.append(ActionInput(action_type="classify_topic", value=topic_match.group(1)))

        # Extract priority
        priority_match = re.search(r'priority:\s*(urgent|normal|low)', response.lower())
        if priority_match:
            actions.append(ActionInput(action_type="classify_priority", value=priority_match.group(1)))

        # Extract response draft
        response_match = re.search(r'response:\s*(.+?)(?:\nroute_to|$)', response, re.DOTALL | re.IGNORECASE)
        if response_match:
            actions.append(ActionInput(action_type="draft_response", value=response_match.group(1).strip()))

        # Extract routing
        route_match = re.search(r'route_to:\s*(support|billing|technical|management)', response.lower())
        if route_match:
            actions.append(ActionInput(action_type="route_to", value=route_match.group(1)))

    return actions


def run_inference(task_name: str, env: EmailTriageEnv) -> Tuple[bool, int, List[float]]:
    """
    Run inference for a single task.

    Returns:
        Tuple of (success, total_steps, list of rewards)
    """
    obs = env.reset()
    rewards = []
    step_count = 0
    max_steps = 200  # Safety limit

    while step_count < max_steps:
        # Check if episode is complete
        if obs.emails_remaining == 0:
            break

        # Build prompt
        prompt = get_task_prompt(task_name, obs.current_email, obs.available_actions)

        try:
            # Call LLM
            response_obj = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )
            llm_response = response_obj.choices[0].message.content

            # Parse actions
            actions = parse_llm_response(task_name, llm_response)

            if not actions:
                # Default action if parsing fails
                actions = [ActionInput(action_type="mark_done", value=None)]

            # Execute each action
            for action in actions:
                step_count += 1

                # Execute action
                new_obs, reward, done, info = env.step(action)

                # Format action string for logging
                action_str = f"{action.action_type}('{action.value}')" if action.value else action.action_type

                # Print STEP line (exactly as specified)
                error_str = info.get("error", None) if info else None
                error_output = error_str if error_str else "null"
                done_str = "true" if done else "false"

                print(f"[STEP] step={step_count} action={action_str} reward={reward.value:.2f} done={done_str} error={error_output}")

                rewards.append(reward.value)
                obs = new_obs

                if done:
                    break

            if done:
                break

        except Exception as e:
            # Print error step and continue
            step_count += 1
            print(f"[STEP] step={step_count} action=none reward=0.00 done=false error={str(e)}")
            rewards.append(0.0)
            # Try to recover by marking done
            try:
                env.step(ActionInput(action_type="mark_done", value=None))
            except:
                pass

    # Calculate success based on grader
    state_dict = env.state()
    grader = env.get_grader()

    # Create State object from dict for grader
    from models import State, EmailResult
    results = [EmailResult(**r) for r in state_dict["results"]]
    state = State(
        task_name=state_dict["task_name"],
        current_email_index=state_dict["current_email_index"],
        total_emails=state_dict["total_emails"],
        results=results,
        cumulative_reward=state_dict["cumulative_reward"],
        step_count=state_dict["step_count"],
        done=state_dict["done"]
    )

    final_score = grader(state)
    success = final_score >= 0.7  # Consider 70% as success threshold

    return success, step_count, rewards


def run_all_tasks():
    """Run inference on all tasks and print summary."""

    tasks = ["priority_classification", "topic_priority_classification", "full_triage"]
    results = {}

    for task_name in tasks:
        print(f"\n{'='*60}")
        print(f"Running task: {task_name}")
        print('='*60)

        # Print START line
        print(f"[START] task={task_name} env=email-triage model={MODEL_NAME}")

        try:
            env = make_env(task_name)
            success, steps, rewards = run_inference(task_name, env)

            results[task_name] = {
                "success": success,
                "steps": steps,
                "rewards": rewards,
                "final_score": sum(r for r in rewards if r > 0)  # Simplified score
            }

            # Print END line
            rewards_str = ",".join(f"{r:.2f}" for r in rewards)
            success_str = "true" if success else "false"
            print(f"[END] success={success_str} steps={steps} rewards={rewards_str}")

        except Exception as e:
            print(f"[END] success=false steps=0 rewards= error={str(e)}")
            results[task_name] = {"success": False, "steps": 0, "rewards": [], "error": str(e)}

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)

    for task_name, result in results.items():
        success_str = "✓" if result.get("success", False) else "✗"
        avg_reward = sum(result.get("rewards", [0])) / max(1, len(result.get("rewards", [1])))
        print(f"{success_str} {task_name}: steps={result.get('steps', 0)}, avg_reward={avg_reward:.2f}")


if __name__ == "__main__":
    run_all_tasks()
