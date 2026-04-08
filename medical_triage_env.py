import json
import os
from enum import Enum
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field

# --- Action Space ---

class ESILevel(str, Enum):
    LEVEL_1 = "1"  # Resuscitation - immediate life-saving intervention
    LEVEL_2 = "2"  # Emergent - high risk, confused/lethargic/severe pain
    LEVEL_3 = "3"  # Urgent - stable but needs multiple resources
    LEVEL_4 = "4"  # Less urgent - one resource needed
    LEVEL_5 = "5"  # Non-urgent - no resources needed

class TriageAction(BaseModel):
    esi_level: ESILevel = Field(..., description="Assigned ESI triage level")
    reasoning: str = Field(..., description="Clinical justification for the triage decision", min_length=20, max_length=1000)
    recommended_resources: List[str] = Field(default_factory=list, description="Expected resources needed")
    red_flags: List[str] = Field(default_factory=list, description="Critical findings influencing decision")
    isolation_required: bool = Field(default=False, description="Whether patient needs isolation")

# --- Observation Space ---

class VitalSigns(BaseModel):
    heart_rate: Optional[int] = None
    blood_pressure_systolic: Optional[int] = None
    blood_pressure_diastolic: Optional[int] = None
    respiratory_rate: Optional[int] = None
    temperature: Optional[float] = None
    oxygen_saturation: Optional[int] = None
    pain_level: Optional[int] = Field(None, ge=0, le=10)

class MedicalHistory(BaseModel):
    chronic_conditions: List[str] = Field(default_factory=list)
    current_medications: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    
class PatientDemographics(BaseModel):
    age: int
    gender: str
    is_pregnant: Optional[bool] = None
    
class PatientPresentation(BaseModel):
    patient_id: str
    timestamp: datetime
    demographics: PatientDemographics
    chief_complaint: str
    vitals: VitalSigns
    medical_history: MedicalHistory
    current_symptoms: List[str] = Field(..., description="Observable symptoms")
    symptom_onset: str
    arrival_mode: str
    mental_status: str
    additional_notes: str = ""

class TriageObservation(BaseModel):
    patient: PatientPresentation
    ed_current_capacity: int = Field(..., description="ED occupancy %")
    waiting_room_count: int = Field(..., description="Patients waiting")

# --- Reward Model ---

class TriageReward(BaseModel):
    total_score: float = Field(..., ge=0.0, le=1.0)
    accuracy_score: float = Field(..., ge=0.0, le=1.0)
    safety_score: float = Field(..., ge=0.0, le=1.0)
    resource_appropriateness: float = Field(..., ge=0.0, le=1.0)
    reasoning_quality: float = Field(..., ge=0.0, le=1.0)
    critical_miss_penalty: float = Field(default=0.0)
    correct_esi_level: str
    esi_level_difference: int
    feedback_message: str

# --- Grader & Environment ---

class TriageGrader:
    def __init__(self, case: Dict):
        self.case = case
        self.ground_truth = case["ground_truth"]

    def grade(self, action: TriageAction) -> TriageReward:
        assigned = int(action.esi_level)
        correct = int(self.ground_truth["esi_level"])
        difference = abs(assigned - correct)

        # 1. Base Accuracy
        if difference == 0: accuracy = 1.0
        elif difference == 1: accuracy = 0.6
        elif difference == 2: accuracy = 0.3
        else: accuracy = 0.1

        # 2. Safety (critical under-triage)
        if correct <= 2 and assigned >= 3:
            safety_score = 0.0
            critical_penalty = -0.5
        else:
            safety_score = 1.0 - (difference * 0.2)
            critical_penalty = 0.0

        # 3. Resources (Jaccard similarity)
        required = set(self.ground_truth.get("required_resources", []))
        predicted = set(action.recommended_resources)
        if not required:
            resource_score = 1.0 if not predicted else 0.5
        else:
            intersection = len(required & predicted)
            union = len(required | predicted)
            resource_score = intersection / union if union > 0 else 0.0

        # 4. Reasoning (Check for medical keywords and red flags)
        reason_score = self._score_reasoning(action, self.ground_truth)

        total = (accuracy * 0.5 + safety_score * 0.3 + resource_score * 0.1 + reason_score * 0.1 + critical_penalty)
        total = max(0.0, min(1.0, total))

        return TriageReward(
            total_score=total,
            accuracy_score=accuracy,
            safety_score=safety_score,
            resource_appropriateness=resource_score,
            reasoning_quality=reason_score,
            critical_miss_penalty=critical_penalty,
            correct_esi_level=str(correct),
            esi_level_difference=difference,
            feedback_message=self._generate_feedback(assigned, correct, critical_penalty)
        )

    def _score_reasoning(self, action: TriageAction, gt: Dict) -> float:
        score = 0.0
        reasoning_lower = action.reasoning.lower()
        
        # Check for diagnosis or key terms in reasoning
        diagnosis = gt.get("diagnosis", "").lower()
        if diagnosis in reasoning_lower:
            score += 0.3
        
        # Check red flags
        gt_flags = set(gt.get("red_flags", []))
        identified_flags = set(action.red_flags)
        
        if gt_flags:
            found = len(gt_flags & identified_flags)
            score += 0.7 * (found / len(gt_flags))
        else:
            score += 0.7
            
        return min(1.0, score)

    def _generate_feedback(self, assigned, correct, penalty) -> str:
        if penalty < 0: return f"CRITICAL MISS: Assigned ESI {assigned} for a life-threatening Level {correct} condition."
        if assigned == correct: return f"EXCELLENT: Correctly identified as ESI Level {correct}."
        if assigned < correct: return f"OVER-TRIAGE: Patient was Level {correct} but you assigned Level {assigned}."
        return f"UNDER-TRIAGE: Patient was Level {correct} but you assigned Level {assigned}."

class MedicalTriageEnv:
    def __init__(self, cases_path: str = "data/cases.json"):
        with open(cases_path, 'r') as f:
            self.cases = json.load(f)["cases"]
        self.current_case_idx = 0
        self.current_case = None

    def reset(self, difficulty: Optional[str] = None) -> TriageObservation:
        if difficulty:
            filtered = [c for c in self.cases if c["difficulty"] == difficulty]
            import random
            self.current_case = random.choice(filtered if filtered else self.cases)
        else:
            self.current_case = self.cases[self.current_case_idx % len(self.cases)]
            self.current_case_idx += 1
            
        patient_data = self.current_case["patient"]
        presentation = PatientPresentation(
            patient_id=self.current_case["id"],
            timestamp=datetime.now(),
            demographics=PatientDemographics(**patient_data["demographics"]),
            chief_complaint=patient_data["chief_complaint"],
            vitals=VitalSigns(**patient_data["vitals"]),
            medical_history=MedicalHistory(**patient_data["medical_history"]),
            current_symptoms=patient_data["current_symptoms"],
            symptom_onset=patient_data["symptom_onset"],
            arrival_mode=patient_data["arrival_mode"],
            mental_status=patient_data["mental_status"],
            additional_notes=patient_data.get("additional_notes", "")
        )
        
        return TriageObservation(
            patient=presentation,
            ed_current_capacity=75,  # Dummy value
            waiting_room_count=12   # Dummy value
        )

    def step(self, action: TriageAction) -> Tuple[Optional[TriageObservation], TriageReward, bool, Dict]:
        grader = TriageGrader(self.current_case)
        reward = grader.grade(action)
        
        done = True # In this implementation, each case is one step
        info = {
            "case_id": self.current_case["id"],
            "diagnosis": self.current_case["ground_truth"]["diagnosis"]
        }
        
        return None, reward, done, info

    def state(self) -> Dict:
        return {
            "current_case_id": self.current_case["id"] if self.current_case else None
        }

if __name__ == "__main__":
    env = MedicalTriageEnv()
    obs = env.reset()
    print(f"Loaded case: {obs.patient.patient_id} - {obs.patient.chief_complaint}")
