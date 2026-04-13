"""
aggregator.py: Mastery Score Calculation and Aggregation

Computes concept mastery scores for each student using:
- Time-weighted accuracy (exponential decay favoring recent attempts)
- Severity-based deduction for identified misconceptions
- Structured output for teacher dashboard

Mastery Score Formula:
    weighted_accuracy = sum(weight_i * is_correct_i) / sum(weight_i) * 100
    where weight_i = e^(i * 0.3) for chronological index i
    
    Then deduct points based on misconception severity:
    - high severity: -10 points
    - medium severity: -5 points
    - low severity: -2 points
    
    Final score clamped to [0, 100]
"""

import json
import logging
import math
import pandas as pd
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


def compute_mastery_scores(
    df: pd.DataFrame,
    misconception_results: list[dict]
) -> dict:
    """
    Compute concept mastery scores for each student using time-weighted accuracy
    and severity-based deductions.
    
    Args:
        df: Clean DataFrame with columns: student_id, concept, is_correct, timestamp, subject
        misconception_results: List of dicts mapping record index to {misconception, explanation, severity}
            Format: [
                {"index": 0, "misconception": "...", "explanation": "...", "severity": "high"},
                ...
            ]
    
    Returns:
        dict: Teacher report format
        {
            "S01": {
                "concepts": {
                    "Fractions": {
                        "mastery_score": 62.5,
                        "identified_misconceptions": ["misconception text 1", ...]
                    }
                }
            }
        }
    """
    
    if df.empty:
        logger.warning("Empty DataFrame; returning empty mastery report")
        return {}
    
    # Sort by timestamp to ensure chronological order
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Build misconception lookup: (student_id, concept) -> list of misconceptions
    misconception_map = defaultdict(lambda: defaultdict(list))
    
    for item in misconception_results:
        record_idx = item.get("index")
        if record_idx is None or record_idx >= len(df):
            continue
        
        row = df.iloc[record_idx]
        student_id = row['student_id']
        concept = row['concept']
        misconception = item.get("misconception", "Unknown")
        severity = item.get("severity", "unknown")
        
        misconception_map[student_id][concept].append({
            "text": misconception,
            "severity": severity
        })
    
    # Group by student and concept
    mastery_report = defaultdict(lambda: {"concepts": {}})
    
    for student_id in df['student_id'].unique():
        student_df = df[df['student_id'] == student_id]
        
        for concept in student_df['concept'].unique():
            concept_df = student_df[student_df['concept'] == concept]
            
            # Sort by timestamp for chronological indexing
            concept_df = concept_df.sort_values('timestamp').reset_index(drop=True)
            
            # Calculate time-weighted accuracy
            if len(concept_df) == 0:
                continue
            
            weights = []
            accuracy_values = []
            severity_deductions = []
            misconception_list = []
            
            for idx, (_, row) in enumerate(concept_df.iterrows()):
                # Apply exponential decay weight
                weight = math.exp(idx * 0.3)
                weights.append(weight)
                
                # Accuracy: 1 if correct, 0 if incorrect
                is_correct = 1.0 if row['is_correct'] else 0.0
                accuracy_values.append(is_correct)
                
                # Collect misconceptions for incorrect answers
                if not row['is_correct']:
                    misconceptions = misconception_map.get(student_id, {}).get(concept, [])
                    
                    # Find misconception for this specific record
                    record_idx = df.index[
                        (df['student_id'] == student_id) & 
                        (df['concept'] == concept) &
                        (df['timestamp'] == row['timestamp'])
                    ].tolist()
                    
                    if record_idx:
                        original_idx = record_idx[0]
                        for item in misconception_results:
                            if item.get("index") == original_idx:
                                misconception_list.append(item.get("misconception", "Unknown"))
                                severity = item.get("severity", "unknown")
                                
                                # Apply severity deduction
                                if severity == "high":
                                    severity_deductions.append(10)
                                elif severity == "medium":
                                    severity_deductions.append(5)
                                elif severity == "low":
                                    severity_deductions.append(2)
                                break
            
            # Calculate weighted accuracy
            total_weight = sum(weights)
            weighted_correct = sum(w * a for w, a in zip(weights, accuracy_values))
            weighted_accuracy = (weighted_correct / total_weight * 100) if total_weight > 0 else 0
            
            # Apply severity deductions
            total_deduction = sum(severity_deductions)
            mastery_score = max(0, min(100, weighted_accuracy - total_deduction))
            
            logger.debug(
                f"{student_id} - {concept}: weighted_accuracy={weighted_accuracy:.1f}, "
                f"deduction={total_deduction}, final_score={mastery_score:.1f}"
            )
            
            # Remove duplicates from misconception list
            unique_misconceptions = list(set(misconception_list))
            
            mastery_report[student_id]["concepts"][concept] = {
                "mastery_score": round(mastery_score, 2),
                "identified_misconceptions": unique_misconceptions
            }
    
    # Convert defaultdict to regular dict for JSON serialization
    return dict(mastery_report)


def save_teacher_report(mastery_report: dict, output_file: str = "teacher_report.json"):
    """
    Save mastery report to JSON file for teacher dashboard.
    
    Args:
        mastery_report: Mastery scores dict
        output_file: Path to output JSON file
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(mastery_report, f, indent=2)
        logger.info(f"Teacher report saved to {output_file}")
    except Exception as e:
        logger.error(f"Failed to save teacher report: {e}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create sample data
    sample_df = pd.DataFrame([
        {
            "student_id": "S01",
            "concept": "Fractions",
            "is_correct": False,
            "timestamp": pd.Timestamp("2023-10-27T10:00:00Z")
        },
        {
            "student_id": "S01",
            "concept": "Fractions",
            "is_correct": True,
            "timestamp": pd.Timestamp("2023-10-27T10:05:00Z")
        }
    ])
    
    sample_misconceptions = [
        {
            "index": 0,
            "misconception": "Added numerators and denominators directly",
            "explanation": "Student did not find common denominator",
            "severity": "high"
        }
    ]
    
    report = compute_mastery_scores(sample_df, sample_misconceptions)
    print(json.dumps(report, indent=2))
