# Medical Triage System - OpenEnv Simulation

## Overview
A high-fidelity simulation of an Emergency Department (ED) triage environment. An AI agent acts as a triage nurse, assigning Emergency Severity Index (ESI) levels (1-5) to incoming patients based on their chief complaints, vital signs, and medical history.

## Features
- **ESI Scoring**: Accurate implementation of the 5-level ESI triage algorithm.
- **Deterministic Grader**: Scores agents based on Accuracy, Safety, Resource Appropriateness, and reasoning quality.
- **Progressive Difficulty**: Tasks ranging from "Easy" (obvious emergencies) to "Hard" (complex multi-factor cases including safeguarding).

## Quick Start

### 1. Build and Run Container
```bash
docker build -t medical-triage-env .
docker run -p 7860:7860 medical-triage-env
```

### 2. Run Baseline Evaluation
Requires `OPENAI_API_KEY` environment variable.
```bash
export OPENAI_API_KEY=sk-...
python baseline_inference.py
```

### 3. User Interface
Launch `python app.py` to interact with the clinical console manually.

## Project Structure
- `medical_triage_env.py`: Core environment and reward logic.
- `app.py`: Gradio dashboard for human triage and visualization.
- `baseline_inference.py`: Automated performance testing with LLMs.
- `data/cases.json`: Database of simulated patient scenarios.
- `openenv.yaml`: OpenEnv metadata.

## Credits
Built as part of the Meta Hackathon - Medical Triage Agent challenge.
