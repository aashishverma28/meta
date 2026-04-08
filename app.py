import gradio as gr
from medical_triage_env import MedicalTriageEnv, TriageAction, ESILevel
import json

env = MedicalTriageEnv()

def triage_patient(esi_level, reasoning, resources, red_flags, isolation):
    # Prepare action
    action = TriageAction(
        esi_level=esi_level,
        reasoning=reasoning,
        recommended_resources=[r.strip() for r in resources.split(",") if r.strip()],
        red_flags=[f.strip() for f in red_flags.split(",") if f.strip()],
        isolation_required=isolation
    )
    
    # Step environment
    _, reward, _, info = env.step(action)
    
    # Format Result Card
    result_html = f"""
    <div style='padding: 20px; border-radius: 12px; background: {"#e8f5e9" if reward.total_score > 0.7 else "#fff3e0" if reward.total_score > 0.4 else "#ffebee"}; border: 2px solid {"#2e7d32" if reward.total_score > 0.7 else "#ef6c00" if reward.total_score > 0.4 else "#c62828"}'>
        <h2 style='margin-top: 0'>Triage Results</h2>
        <p><b>Score:</b> {reward.total_score:.2f} / 1.00</p>
        <p><b>Correct ESI:</b> Level {reward.correct_esi_level}</p>
        <p><b>Assigned ESI:</b> Level {action.esi_level}</p>
        <p><b>Feedback:</b> {reward.feedback_message}</p>
        <p><b>Actual Diagnosis:</b> {info['diagnosis']}</p>
    </div>
    """
    
    score_data = {
        "Accuracy": reward.accuracy_score,
        "Safety": reward.safety_score,
        "Resources": reward.resource_appropriateness,
        "Reasoning": reward.reasoning_quality
    }
    
    return result_html, score_data

def load_case(difficulty):
    obs = env.reset(difficulty=difficulty)
    patient = obs.patient
    
    # Patient Summary Card
    summary = f"""
    <div style='background: #f1f3f4; padding: 20px; border-radius: 12px; margin-bottom: 20px;'>
        <h2 style='margin-top: 0'>Case {patient.patient_id}</h2>
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 10px;'>
            <div><b>Demographics:</b> {patient.demographics.age}yo {patient.demographics.gender}</div>
            <div><b>Chief Complaint:</b> <span style='color: #d32f2f; font-weight: bold;'>{patient.chief_complaint}</span></div>
            <div><b>Arrival:</b> {patient.arrival_mode}</div>
            <div><b>Status:</b> {patient.mental_status.capitalize()}</div>
        </div>
    </div>
    """
    
    # Vitals Card
    vitals = patient.vitals
    vitals_html = f"""
    <div style='display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 10px;'>
        <div style='background: white; border: 1px solid #ddd; padding: 10px; border-radius: 8px; text-align: center'>
            <small>HR</small><br><b>{vitals.heart_rate}</b>
        </div>
        <div style='background: white; border: 1px solid #ddd; padding: 10px; border-radius: 8px; text-align: center'>
            <small>BP</small><br><b>{vitals.blood_pressure_systolic}/{vitals.blood_pressure_diastolic}</b>
        </div>
        <div style='background: white; border: 1px solid #ddd; padding: 10px; border-radius: 8px; text-align: center'>
            <small>RR</small><br><b>{vitals.respiratory_rate}</b>
        </div>
        <div style='background: white; border: 1px solid #ddd; padding: 10px; border-radius: 8px; text-align: center'>
            <small>O2 Sat</small><br><b>{vitals.oxygen_saturation}%</b>
        </div>
    </div>
    """
    
    med_text = f"**Symptoms:** {', '.join(patient.current_symptoms)}\n\n"
    med_text += f"**Onset:** {patient.symptom_onset}\n\n"
    med_text += f"**History:** {', '.join(patient.medical_history.chronic_conditions) or 'None'}\n\n"
    med_text += f"**Notes:** {patient.additional_notes}\n\n"

    return summary + vitals_html, med_text

# Create Interface
with gr.Blocks(theme=gr.themes.Soft(), title="AI Medical Triage Simulation") as demo:
    gr.Markdown("# 🏥 Medical Triage OpenEnv Console")
    
    with gr.Row():
        diff_radio = gr.Radio(["easy", "medium", "hard"], label="Select Difficulty", value="easy")
        load_btn = gr.Button("Load Next Case")

    with gr.Row():
        with gr.Column(scale=2):
            patient_summary = gr.HTML("Select a difficulty and click 'Load Next Case' to begin.")
            detailed_info = gr.Markdown()
            
        with gr.Column(scale=1):
            gr.Markdown("### 🩺 Triage Action")
            esi_input = gr.Radio(choices=[(f"Level {e.value}", e.value) for e in ESILevel], label="ESI Level")
            reasoning_input = gr.Textbox(label="Reasoning", placeholder="Detail your clinical justification here...", lines=3)
            resources_input = gr.Textbox(label="Resources (comma separated)", placeholder="e.g., labs, imaging, consult")
            flags_input = gr.Textbox(label="Red Flags (comma separated)", placeholder="e.g., hemodynamic instability")
            isolation_input = gr.Checkbox(label="Isolation Required?")
            submit_btn = gr.Button("Submit Triage", variant="primary")

    with gr.Row():
        results_area = gr.HTML()
        metrics_area = gr.Label(label="Component Scores")

    # Wire up events
    load_btn.click(load_case, inputs=[diff_radio], outputs=[patient_summary, detailed_info])
    submit_btn.click(triage_patient, 
                     inputs=[esi_input, reasoning_input, resources_input, flags_input, isolation_input], 
                     outputs=[results_area, metrics_area])

if __name__ == "__main__":
    demo.launch()
