"""
llm_analyzer.py: Misconception Analysis using LLM

Analyzes student misconceptions using Google's Gemini API with two prompting strategies:
1. Zero-shot: Direct instruction with minimal context
2. Few-shot: Includes example (question, answer, misconception) pairs for better guidance

Includes fallback to mock analysis when API is unavailable or fails.
"""

import json
import logging
import os
from typing import Optional
import re

# Try to import Gemini API client
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

logger = logging.getLogger(__name__)

# Gemini model to use
GEMINI_MODEL = "gemini-1.5-flash"

# JSON schema that LLM must follow
JSON_SCHEMA = {
    "misconception": "short label, e.g. 'Added denominators directly'",
    "explanation": "one sentence explaining the student's error",
    "severity": "low | medium | high"
}


def build_prompt_zero_shot(record: dict) -> str:
    """
    Build a zero-shot prompt for misconception analysis.
    
    This strategy provides the problem directly without examples,
    relying on the model's inherent reasoning ability.
    
    Args:
        record: Student interaction record with question, answers, etc.
        
    Returns:
        str: Prompt text for LLM
    """
    prompt = f"""You are an educational data analyst. Analyze why a student got a math or physics question wrong.

Question: {record.get('question_text', 'N/A')}
Correct Answer: {record.get('correct_answer', 'N/A')}
Student's Answer: {record.get('student_answer', 'N/A')}
Concept: {record.get('concept', 'N/A')}
Subject: {record.get('subject', 'N/A')}

IMPORTANT: You must respond ONLY with valid JSON, nothing else. No explanations, no markdown, no code blocks.
Your response must contain exactly these three keys:
- "misconception": A short label describing the error (e.g., "Added denominators directly")
- "explanation": One sentence explaining why the student made this error
- "severity": One of: "low", "medium", or "high"

If you cannot determine the misconception, respond with:
{{"misconception": "Unable to determine", "explanation": "Insufficient context", "severity": "low"}}

Respond with ONLY the JSON object:"""
    
    return prompt


def build_prompt_few_shot(record: dict) -> str:
    """
    Build a few-shot prompt for misconception analysis.
    
    This strategy includes 2 example (question, answer, misconception) pairs
    to guide the model toward better reasoning by demonstration.
    
    ANALYSIS: Few-shot prompting works better than zero-shot because:
    1. It provides concrete examples that anchor the model's reasoning
    2. It explicitly demonstrates the desired output format and reasoning pattern
    3. It reduces ambiguity in what constitutes a "misconception"
    4. It helps prevent hallucinations by showing realistic misconception labels
    
    Args:
        record: Student interaction record with question, answers, etc.
        
    Returns:
        str: Prompt text with examples
    """
    prompt = f"""You are an educational data analyst. Analyze why a student got a math or physics question wrong.

Here are 2 example (question, student_answer, correct_answer) → (misconception, explanation, severity) pairs:

Example 1:
Question: "What is 1/2 + 1/3?"
Student's Answer: "2/5"
Correct Answer: "5/6"
Expected Analysis:
{{"misconception": "Added numerators and denominators separately", "explanation": "Student added 1+1=2 and 2+3=5 instead of finding a common denominator", "severity": "medium"}}

Example 2:
Question: "A car travels 100 m in 5 seconds. What is average speed?"
Student's Answer: "5 m/s"
Correct Answer: "20 m/s"
Expected Analysis:
{{"misconception": "Divided time by distance instead of distance by time", "explanation": "Student computed 5÷100 instead of 100÷5, confusing the formula", "severity": "high"}}

Now analyze this student's response:

Question: {record.get('question_text', 'N/A')}
Correct Answer: {record.get('correct_answer', 'N/A')}
Student's Answer: {record.get('student_answer', 'N/A')}
Concept: {record.get('concept', 'N/A')}
Subject: {record.get('subject', 'N/A')}

IMPORTANT: You must respond ONLY with valid JSON, nothing else. No explanations, no markdown, no code blocks.
Your response must contain exactly these three keys:
- "misconception": A short label describing the error
- "explanation": One sentence explaining why the student made this error
- "severity": One of: "low", "medium", or "high"

Respond with ONLY the JSON object:"""
    
    return prompt


def parse_json_response(response_text: str) -> Optional[dict]:
    """
    Safely parse JSON response from LLM, handling markdown fences and whitespace.
    
    Args:
        response_text: Raw text response from LLM
        
    Returns:
        dict or None: Parsed JSON dict, or None if parsing fails
    """
    if not response_text:
        return None
    
    try:
        # Remove markdown code fence if present
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        
        text = text.strip()
        
        # Parse JSON
        result = json.loads(text)
        
        # Validate required keys
        required_keys = {"misconception", "explanation", "severity"}
        if not required_keys.issubset(result.keys()):
            logger.warning(f"Response missing required keys: {result.keys()}")
            return None
        
        # Validate severity value
        if result.get("severity") not in ["low", "medium", "high"]:
            logger.warning(f"Invalid severity value: {result.get('severity')}")
            return None
        
        return result
    
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse JSON response: {e}\nResponse: {response_text[:100]}")
        return None
    except Exception as e:
        logger.warning(f"Unexpected error parsing response: {e}")
        return None


def analyze_misconception(record: dict, use_few_shot: bool = False) -> dict:
    """
    Analyze student misconception using Google Gemini API.
    
    Falls back to gracefully if API is unavailable, API key is not set,
    or any error occurs during analysis.
    
    Args:
        record: Student interaction record
        use_few_shot: If True, use few-shot prompting; else zero-shot
        
    Returns:
        dict: Misconception analysis with keys:
            - "misconception": short label
            - "explanation": one sentence explanation
            - "severity": "low" | "medium" | "high"
            or fallback dict if analysis fails
    """
    
    if not GEMINI_AVAILABLE:
        logger.info("Gemini API not available; using mock analysis")
        return mock_analyze_misconception(record)
    
    # Check for API key
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.info("GEMINI_API_KEY not set; using mock analysis")
        return mock_analyze_misconception(record)
    
    try:
        # Configure Gemini API
        genai.configure(api_key=api_key)
        
        # Build prompt
        if use_few_shot:
            prompt = build_prompt_few_shot(record)
            logger.debug("Using few-shot prompting strategy")
        else:
            prompt = build_prompt_zero_shot(record)
            logger.debug("Using zero-shot prompting strategy")
        
        # Call Gemini API
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,  # Lower temperature for more deterministic output
                "max_output_tokens": 200,  # Keep responses concise
            }
        )
        
        # Parse response
        if not response.text:
            logger.warning("Empty response from Gemini API")
            return get_fallback_analysis()
        
        parsed = parse_json_response(response.text)
        if parsed is None:
            logger.warning(f"Failed to parse Gemini response: {response.text[:100]}")
            return get_fallback_analysis()
        
        return parsed
    
    except Exception as e:
        logger.warning(f"Gemini API error: {type(e).__name__}: {str(e)}")
        return get_fallback_analysis()


def mock_analyze_misconception(record: dict) -> dict:
    """
    Mock LLM analysis using keyword matching.
    
    This function simulates an LLM response based on pattern matching.
    If using a real API, the exact prompts used would be:
    
    ZERO-SHOT PROMPT:
    "You are an educational data analyst. Analyze why a student got a math or physics 
    question wrong. [question details]. Respond ONLY with valid JSON containing 
    'misconception', 'explanation', and 'severity' keys."
    
    FEW-SHOT PROMPT:
    "You are an educational data analyst. [Include 2 example question-answer-misconception 
    pairs showing the desired reasoning pattern]. Now analyze this student's response: 
    [question details]. Respond ONLY with valid JSON..."
    
    Args:
        record: Student interaction record
        
    Returns:
        dict: Plausible misconception analysis based on keyword patterns
    """
    
    student_answer = str(record.get('student_answer', '')).lower()
    correct_answer = str(record.get('correct_answer', '')).lower()
    concept = str(record.get('concept', '')).lower()
    question = str(record.get('question_text', '')).lower()
    
    # Common misconception patterns
    
    # Fraction misconceptions
    if 'fraction' in concept or '/' in question:
        if student_answer in ['+/+', '2/5', '2/4']:
            return {
                "misconception": "Added numerators and denominators separately",
                "explanation": "Student added individual digits instead of finding common denominator",
                "severity": "high"
            }
        elif 'multiply' in question and '/' in student_answer:
            return {
                "misconception": "Multiplied numerics without simplification",
                "explanation": "Student computed multiplication but did not simplify fraction",
                "severity": "medium"
            }
    
    # Kinematics / Physics misconceptions
    if 'kinematics' in concept.lower() or 'speed' in question or 'velocity' in question:
        # Check if student divided time by distance instead of distance by time
        try:
            if '/' in student_answer and '/' not in correct_answer:
                return {
                    "misconception": "Divided time by distance instead of distance by time",
                    "explanation": "Student reversed the formula, computing time÷distance instead of distance÷time",
                    "severity": "high"
                }
        except:
            pass
        
        if 'speed' in question and concept == 'kinematics':
            return {
                "misconception": "Confused distance with time in speed calculation",
                "explanation": "Student used time as numerator instead of distance in speed = distance/time",
                "severity": "high"
            }
    
    # Newton's Laws
    if 'newton' in concept.lower() or 'force' in question or 'acceleration' in question:
        if 'force' in question:
            return {
                "misconception": "Multiplied force and mass instead of dividing",
                "explanation": "Student computed F*m instead of F/m, violating Newton's second law F=ma",
                "severity": "high"
            }
    
    # Algebra misconceptions
    if 'algebra' in concept.lower() or 'solve' in question or 'expand' in question:
        if 'expand' in question and '**' in student_answer or '^' in student_answer:
            return {
                "misconception": "Forgot middle term in binomial expansion",
                "explanation": "Student expanded (x+2)² as x²+4 instead of x²+4x+4, missing the 4x term",
                "severity": "high"
            }
        if 'solve' in question:
            return {
                "misconception": "Arithmetic error in equation solving",
                "explanation": "Student made a calculation mistake while isolating the variable",
                "severity": "medium"
            }
    
    # Geometry misconceptions
    if 'geometry' in concept.lower() or 'area' in question or 'circumference' in question or 'circle' in question:
        if 'circumference' in question and 'circle' in question:
            return {
                "misconception": "Used area formula instead of circumference formula",
                "explanation": "Student computed πr² (area) instead of 2πr (circumference)",
                "severity": "high"
            }
        if 'area' in question and 'rectangle' in question:
            return {
                "misconception": "Off-by-one error or rounding mistake",
                "explanation": "Student miscalculated the product of dimensions",
                "severity": "low"
            }
    
    # Default fallback
    return {
        "misconception": "Calculation or reasoning error",
        "explanation": "Student's answer diverges from correct answer but specific error pattern unclear",
        "severity": "medium"
    }


def get_fallback_analysis() -> dict:
    """
    Return fallback misconception analysis when API analysis fails.
    
    Returns:
        dict: Minimal valid misconception dict
    """
    return {
        "misconception": "Unknown",
        "explanation": "Analysis failed - API error or unavailable",
        "severity": "unknown"
    }


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    sample_record = {
        "student_id": "S01",
        "subject": "Math",
        "concept": "Fractions",
        "question_text": "1/2 + 1/3 = ?",
        "correct_answer": "5/6",
        "student_answer": "2/5"
    }
    
    # Test zero-shot
    print("Zero-shot analysis:")
    result_zero = analyze_misconception(sample_record, use_few_shot=False)
    print(json.dumps(result_zero, indent=2))
    
    print("\nFew-shot analysis:")
    result_few = analyze_misconception(sample_record, use_few_shot=True)
    print(json.dumps(result_few, indent=2))
