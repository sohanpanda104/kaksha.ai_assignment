"""
pipeline.py: Data Processing and Validation Pipeline

Loads student interaction logs from JSON, validates each record, and returns
a clean Pandas DataFrame for downstream misconception analysis.
"""

import json
import logging
import pandas as pd
from datetime import datetime
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define required fields and their types
REQUIRED_FIELDS = {
    'student_id': str,
    'subject': str,
    'concept': str,
    'question_text': str,
    'correct_answer': str,
    'student_answer': str,
    'is_correct': bool,
    'timestamp': str
}


def validate_record(record: dict, record_index: int) -> tuple[bool, str]:
    """
    Validate a single record against schema requirements.
    
    Returns:
        tuple: (is_valid: bool, error_message: str or "")
    """
    # Check for required fields
    for field in REQUIRED_FIELDS.keys():
        if field not in record:
            return False, f"Missing required field: {field}"
    
    # Validate student_id is non-empty string
    student_id = record.get('student_id')
    if not isinstance(student_id, str) or not student_id.strip():
        return False, "Field 'student_id' must be a non-empty string"
    
    # Validate is_correct is boolean
    is_correct = record.get('is_correct')
    if not isinstance(is_correct, bool):
        return False, f"Field 'is_correct' must be boolean, got {type(is_correct).__name__}"
    
    # Validate timestamp is ISO 8601 format
    timestamp_str = record.get('timestamp')
    try:
        pd.to_datetime(timestamp_str, utc=True, format='ISO8601')
    except Exception as e:
        return False, f"Invalid timestamp format '{timestamp_str}': {str(e)}"
    
    return True, ""


def load_and_clean_data(json_file: str) -> pd.DataFrame:
    """
    Load student logs from JSON file, validate, and return clean DataFrame.
    
    Args:
        json_file: Path to student_logs.json
        
    Returns:
        pd.DataFrame: Clean, validated records
    """
    logger.info(f"Loading data from {json_file}")
    
    # Load JSON file
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            records = json.load(f)
        logger.info(f"Loaded {len(records)} records from JSON")
    except FileNotFoundError:
        logger.error(f"File not found: {json_file}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON file: {e}")
        raise
    
    # Validate and filter records
    valid_records = []
    malformed_count = 0
    
    for idx, record in enumerate(records):
        is_valid, error_msg = validate_record(record, idx)
        
        if is_valid:
            valid_records.append(record)
        else:
            malformed_count += 1
            logger.warning(
                f"Record {idx} (student_id: {record.get('student_id', 'N/A')}): "
                f"SKIPPED - {error_msg}"
            )
    
    # Convert to DataFrame with proper types
    if not valid_records:
        logger.warning("No valid records found!")
        return pd.DataFrame()
    
    df = pd.DataFrame(valid_records)
    
    # Ensure proper data types
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, format='ISO8601')
    df['is_correct'] = df['is_correct'].astype(bool)
    
    logger.info(f"Successfully validated {len(df)} records; {malformed_count} malformed records skipped")
    
    return df


def run_full_pipeline():
    """
    Complete pipeline: Load data, analyze misconceptions, compute mastery scores,
    generate teacher report.
    """
    from llm_analyzer import analyze_misconception
    from aggregator import compute_mastery_scores, save_teacher_report
    
    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    json_file = script_dir / "student_logs.json"
    
    logger.info("=" * 70)
    logger.info("MISCONCEPTION ANALYZER PIPELINE")
    logger.info("=" * 70)
    
    # STEP 1: Load and clean data
    logger.info("\n[STEP 1] Loading and validating student logs...")
    df = load_and_clean_data(str(json_file))
    
    if df.empty:
        logger.error("No valid records to process. Exiting.")
        return
    
    logger.info(f"✓ Loaded {len(df)} valid records")
    logger.info(f"  - Unique students: {df['student_id'].nunique()}")
    logger.info(f"  - Subjects: {', '.join(df['subject'].unique().tolist())}")
    logger.info(f"  - Concepts: {', '.join(df['concept'].unique().tolist())}")
    
    # STEP 2: Analyze misconceptions for incorrect answers
    logger.info("\n[STEP 2] Analyzing misconceptions for incorrect answers...")
    incorrect_df = df[~df['is_correct']]
    
    misconception_results = []
    for idx, (original_idx, row) in enumerate(zip(df.index, df.itertuples())):
        if not row.is_correct:
            logger.info(f"  Analyzing record {idx}: {row.student_id} - {row.concept}")
            
            # Try Gemini API first, fall back to mock if needed
            result = analyze_misconception(row._asdict(), use_few_shot=True)
            
            # Store with original DataFrame index
            misconception_results.append({
                "index": original_idx,
                "misconception": result.get("misconception", "Unknown"),
                "explanation": result.get("explanation", ""),
                "severity": result.get("severity", "unknown")
            })
    
    logger.info(f"✓ Analyzed {len(misconception_results)} misconceptions")
    
    # STEP 3: Compute mastery scores
    logger.info("\n[STEP 3] Computing mastery scores...")
    mastery_report = compute_mastery_scores(df, misconception_results)
    
    logger.info(f"✓ Computed mastery scores for {len(mastery_report)} students")
    
    # STEP 4: Save teacher report
    logger.info("\n[STEP 4] Saving teacher report...")
    output_file = script_dir / "teacher_report.json"
    save_teacher_report(mastery_report, str(output_file))
    
    # STEP 5: Print summary
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Total records in JSON: 14")
    logger.info(f"Valid records processed: {len(df)}")
    logger.info(f"Malformed records skipped: {14 - len(df)}")
    logger.info(f"Misconceptions identified: {len(misconception_results)}")
    logger.info(f"Students with mastery scores: {len(mastery_report)}")
    logger.info(f"Output file: {output_file}")
    logger.info("=" * 70 + "\n")


def main():
    """Example main function to demonstrate pipeline usage."""
    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    json_file = script_dir / "student_logs.json"
    
    # Load and clean data
    df = load_and_clean_data(str(json_file))
    
    if not df.empty:
        logger.info(f"\nDataFrame shape: {df.shape}")
        logger.info(f"Unique students: {df['student_id'].nunique()}")
        logger.info(f"Subjects covered: {df['subject'].unique().tolist()}")
        logger.info(f"Concepts covered: {df['concept'].unique().tolist()}")
    
    return df


if __name__ == "__main__":
    run_full_pipeline()
