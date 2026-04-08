import os
import json
from openai import OpenAI
from medical_triage_env import MedicalTriageEnv, TriageAction, ESILevel

def create_triage_prompt(observation):
    patient = observation.patient
    prompt = f"""You are an experienced emergency department triage nurse. Evaluate this patient and assign an ESI level (1-5).

**Patient Information:**
- Age: {patient.demographics.age}, Gender: {patient.demographics.gender}
- Chief Complaint: {patient.chief_complaint}
- Symptom Onset: {patient.symptom_onset}
- Arrival Mode: {patient.arrival_mode}
- Mental Status: {patient.mental_status}

**Vital Signs:**
- Heart Rate: {patient.vitals.heart_rate} bpm
- BP: {patient.vitals.blood_pressure_systolic}/{patient.vitals.blood_pressure_diastolic} mmHg
- RR: {patient.vitals.respiratory_rate}, Temp: {patient.vitals.temperature}, O2: {patient.vitals.oxygen_saturation}%
- Pain Level: {patient.vitals.pain_level}/10

**Symptoms:** {', '.join(patient.current_symptoms)}
**History:** {', '.join(patient.medical_history.chronic_conditions) or 'None'}

ESI Levels: 1 (Resuscitation), 2 (Emergent), 3 (Urgent), 4 (Less urgent), 5 (Non-urgent).

Respond in JSON ONLY:
{{
    "esi_level": "1-5",
    "reasoning": "detailed clinical reasoning",
    "recommended_resources": ["list", "of", "resources"],
    "red_flags": ["critical", "findings"],
    "isolation_required": true/false
}}"""
    return prompt

def run_baseline(difficulty="easy", num_episodes=2):
    env = MedicalTriageEnv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found. Skipping LLM call.")
        return 0.0
        
    client = OpenAI(api_key=api_key)
    scores = []

    for ep in range(num_episodes):
        obs = env.reset(difficulty=difficulty)
        prompt = create_triage_prompt(obs)
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": "Expert triage nurse."}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        action = TriageAction(**result)
        
        _, reward, _, info = env.step(action)
        scores.append(reward.total_score)
        print(f"[{difficulty}] Case {info['case_id']}: Score {reward.total_score:.2f} | Assigned {action.esi_level} | Correct {reward.correct_esi_level}")

    avg = sum(scores)/len(scores) if scores else 0
    return avg

if __name__ == "__main__":
    print("Starting Medical Triage Baseline Evaluation...\n")
    for diff in ["easy", "medium", "hard"]:
        avg_score = run_baseline(diff)
        print(f"Average {diff.capitalize()} Score: {avg_score:.3f}\n")
