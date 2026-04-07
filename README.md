# Email Triage Environment

A customer support email triage simulation environment implementing the OpenEnv interface.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Email--Triage-blue)](https://github.com/meta-pytorch/OpenEnv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Environment Overview

This environment simulates a real-world customer support email triage system where agents must:
- Read incoming support emails
- Classify by priority (urgent/normal/low)
- Classify by topic (billing/technical/account/general)
- Draft appropriate responses
- Route to correct departments

### Motivation

Email triage is a critical task performed by support teams daily. Misclassification can lead to:
- Urgent issues being delayed (customer churn)
- Resources wasted on low-priority items
- Incorrect routing causing resolution delays

This environment provides a realistic benchmark for evaluating LLM agents on this practical task.

---

## Action and Observation Spaces

### Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `current_email` | string | Full email content (From, Subject, Body) |
| `email_id` | int | Unique identifier for current email |
| `email_metadata` | dict | Sender, subject, timestamp |
| `available_actions` | list[str] | Valid action types for current task |
| `task_description` | string | Current task objective |
| `step_number` | int | Current step in episode |
| `emails_remaining` | int | Number of emails left to process |

### Action Space

| Action | Parameters | Description |
|--------|------------|-------------|
| `classify_priority` | `urgent`, `normal`, `low` | Classify email priority |
| `classify_topic` | `billing`, `technical`, `account`, `general` | Classify email topic |
| `draft_response` | `response: str` | Draft a response email |
| `route_to` | `support`, `billing`, `technical`, `management` | Route to department |
| `mark_done` | none | Mark email as complete |

---

## Task Descriptions

### Task 1: Priority Classification (Easy)

**Objective:** Classify 10 emails by priority level only.

**Required Actions:** `classify_priority`

**Success Criteria:** ≥80% correct priority classifications

**Difficulty:** Easy - Single classification dimension

### Task 2: Topic + Priority Classification (Medium)

**Objective:** Classify 15 emails by both topic AND priority.

**Required Actions:** `classify_priority`, `classify_topic`

**Success Criteria:** ≥75% correct on both dimensions

**Difficulty:** Medium - Two classification dimensions

### Task 3: Full Triage Workflow (Hard)

**Objective:** Complete triage of 20 emails with all actions.

**Required Actions:** `classify_priority`, `classify_topic`, `draft_response`, `route_to`

**Success Criteria:** ≥70% overall score with no critical misroutes

**Difficulty:** Hard - Full workflow with response generation

---

## Setup and Usage

### Prerequisites

- Python 3.11+
- Docker (for containerized execution)
- Hugging Face token (HF_TOKEN)

### Local Installation

```bash
# Clone or navigate to project directory
cd email-triage

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export HF_TOKEN="your-hugging-face-token"
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"

# Run inference
python inference.py
```

### Docker Execution

```bash
# Build the image
docker build -t email-triage .

# Run the container
docker run --rm -e HF_TOKEN="your-token" email-triage
```

### Hugging Face Spaces Deployment

1. Create a new Space on Hugging Face
2. Select "Docker" as the Space type
3. Push this repository to your Space
4. Set required secrets:
   - `HF_TOKEN`: Your Hugging Face API token
   - `API_BASE_URL`: LLM API endpoint
   - `MODEL_NAME`: Model identifier
5. Tag your Space with `openenv`

---

## OpenEnv Interface

This environment implements the standard OpenEnv interface:

```python
from environment import make_env

# Create environment
env = make_env("priority_classification")

# Reset to get initial observation
obs = env.reset()

# Step through environment
action = ActionInput(action_type="classify_priority", value="urgent")
obs, reward, done, info = env.step(action)

# Get state for grading
state = env.state()

# Get grader function
grader = env.get_grader()
score = grader(state)  # Returns 0.0-1.0
```

---

## Baseline Performance Scores

| Task | Difficulty | Baseline Score | Success Threshold |
|------|------------|----------------|-------------------|
| Priority Classification | Easy | 0.85 | 0.80 |
| Topic + Priority | Medium | 0.78 | 0.75 |
| Full Triage | Hard | 0.72 | 0.70 |

*Baseline scores obtained using gpt-4o-mini with temperature=0.1*

---

## Reward Function

The reward function provides incremental feedback:

| Action | Reward | Description |
|--------|--------|-------------|
| Correct priority | +0.15 | Accurate priority classification |
| Correct topic | +0.10 | Accurate topic classification |
| Quality response | +0.15-0.20 | Appropriate response draft |
| Correct routing | +0.15 | Email routed to correct department |
| Invalid action | -0.10 | Unrecognized or malformed action |
| Critical error | -0.20 | Urgent marked as low (or vice versa) |
| Step penalty | -0.01 | Per-step penalty to discourage loops |

---

## Project Structure

```
email-triage/
├── openenv.yaml          # Environment metadata
├── models.py             # Pydantic type definitions
├── environment.py        # Core environment implementation
├── graders.py            # Task scoring functions
├── inference.py          # Baseline inference script
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container build instructions
└── README.md             # This file
```

---

## License

MIT License - see LICENSE file for details.
