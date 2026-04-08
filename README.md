---
title: Medical Triage AI
emoji: 🏥
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "3.40.0"
python_version: "3.10"
app_file: app.py
pinned: false
---

# 🏥 Medical Triage System - OpenEnv Simulation

## 🌟 Overview
A high-fidelity simulation of an Emergency Department (ED) triage environment. This project uses AI agents to act as triage nurses, assigning **Emergency Severity Index (ESI)** levels (1-5) to incoming patients based on their chief complaints, vital signs, and medical history.

Built for the **Meta Hackathon - Medical Triage Agent challenge**, this system provides a robust framework for evaluating medical decision-making in high-stakes environments.

## 🚀 Features
- **ESI-5 Scoring Engine**: Complete implementation of the 5-level Emergency Severity Index.
- **Interactive Clinical Console**: A modern Gradio-based dashboard for human-in-the-loop triage.
- **Deterministic Evaluation**: Automated grading based on clinical Accuracy, Patient Safety, Resource Appropriateness, and reasoning quality.
- **Progressive Difficulty**: Scenarios ranging from clear-cut emergencies to complex, multi-factor cases.
- **LLM Baseline Tests**: Out-of-the-box support for evaluating LLMs (OpenAI, etc.) as triage agents.

## 🛠️ Installation & Setup

### Local Setup
1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd "Meta Hackathon"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```

### Using Docker
```bash
docker build -t medical-triage-env .
docker run -p 7860:7860 -e OPENAI_API_KEY=sk-... medical-triage-env
```

## 🖥️ Usage

### 1. Launch the Clinical Console
Interact with the simulation manually to understand the triage process.
```bash
python app.py
```
*Access via browser at `http://localhost:7860`*

### 2. Run Automated Evaluation
Evaluate an AI agent across multiple test cases.
```bash
python baseline_inference.py
```

### 3. Run Unit Tests
Verify the environment logic and rewards.
```bash
pytest
```

## 🧠 Technical Deep-Dive

### The ESI Algorithm
The environment follows the standardized ESI triage algorithm:
- **Level 1**: Immediate life-saving intervention required.
- **Level 2**: High-risk situation, confused/lethargic/distressed, or severe pain.
- **Level 3**: Multiple resources required; stable vitals.
- **Level 4**: Single resource required.
- **Level 5**: No resources required.

### Reward Function
The agent's action is scored from `0.0` to `1.0` based on:
- **Accuracy (40%)**: Correctness of the ESI level.
- **Safety (30%)**: Penalty for under-triaging critical cases.
- **Resource Appropriateness (15%)**: Correct identification of necessary medical resources.
- **Reasoning (15%)**: Clinical justification quality.

## 📂 Project Structure
- `medical_triage_env.py`: The Core OpenAI Gym-style environment.
- `app.py`: Gradio dashboard implementation.
- `baseline_inference.py`: Evaluation script for LLM agents.
- `data/cases.json`: Curated dataset of simulated patient scenarios.
- `openenv.yaml`: Metadata for the OpenEnv framework.

## 📜 Credits & License
- **Author**: Antigravity AI
- **Event**: Meta Hackathon 2024
- **License**: MIT
