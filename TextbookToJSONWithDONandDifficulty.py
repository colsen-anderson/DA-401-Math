import os
import json
import time
from pathlib import Path
from google import genai
from google.genai import types, errors

# ============================================
# API SETUP
# ============================================
try:
    import gemini_api_key
    API_KEY = gemini_api_key.get_api_key()
except (ImportError, AttributeError):
    API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your environment or gemini_api_key.py.")

client = genai.Client(api_key=API_KEY)

# ============================================
# FEW-SHOT SCHEMA & EXAMPLES
# ============================================
textbook_problem_data = [
    {
        "book": "OpenStax Algebra 1",
        "unit": "5",
        "lesson": "5.2",
        "block_code": "5.2.5",
        "section_title": "Practice",
        "problem_number": "1",
        "problem_context": "--",
        "problem_text": "Simplify the expression: 81^{\\frac{1}{4}}",
        "depth_of_knowledge": "1",
        "solution_text": "3",
        "mapped_standard": "A1.NR.2.1",
        "extraction_metadata": {
            "source_url": "https://openstax.org/books/algebra-1/pages/5-2-5-practice",
            "indicator_alignment": "Translate between rational exponents and radical expressions of irrational and rational numbers. Limit to square and cube roots."
        }
    },
    {
        "book": "OpenStax Algebra 1",
        "unit": "1",
        "lesson": "1.1",
        "block_code": "1.1.5",
        "section_title": "Practice",
        "problem_number": "2",
        "problem_context": "For questions 1 – 5, use the following scenario to identify the expression, equation, or inequality described. To support a local senior citizens center, a student club sent a flier home to the students in the school. The flier said, 'Please bring in money to support the senior citizens center. Paper money and coins accepted!' Their goal is to raise dollars. Choose the expression, equation, or inequality, from the list, that describes the given quantity.",
        "problem_text": "The dollar amount the club would have if every student at the school donated 50 cents to the cause. Assume there are n students",
        "depth_of_knowledge": "2",
        "solution_text": "0.5n",
        "mapped_standard": "A1.PAFR.2.6",
        "extraction_metadata": {
            "source_url": "https://openstax.org/books/algebra-1/pages/1-1-5-practice",
            "indicator_alignment": "Create symbolic representations of linear and exponential functions, including arithmetic and geometric sequences, given graphs, verbal descriptions, and tables."
        }
    },
    {
        "book": "OpenStax Algebra 1",
        "unit": "6",
        "lesson": "6.1",
        "block_code": "6.1.6",
        "section_title": "Practice",
        "problem_number": "2",
        "problem_context": "Simplify each expression completely",
        "problem_text": "(8k^2 - 3k + 14) + (8k + 17)",
        "depth_of_knowledge": "1",
        "solution_text": "8k^2 + 5k + 31",
        "mapped_standard": "A1.PAFR.1.4",
        "extraction_metadata": {
            "source_url": "https://openstax.org/books/algebra-1/pages/6-1-6-practice",
            "indicator_alignment": "Add, subtract, and multiply polynomials with initial terms up to a degree of 2."
        }
    },
    {
        "book": "OpenStax Algebra 1",
        "unit": "9",
        "lesson": "9.2",
        "block_code": "9.2.5",
        "section_title": "Practice",
        "problem_number": "15",
        "problem_context": "For questions 15 - 20, choose the equivalent equation with a perfect square on one side.",
        "problem_text": "x^2 + 8x = 2",
        "depth_of_knowledge": "2",
        "solution_text": "(x+4)^2 = 18",
        "mapped_standard": "A1.PAFR.2.2",
        "extraction_metadata": {
            "source_url": "https://openstax.org/books/algebra-1/pages/9-2-5-practice",
            "indicator_alignment": "Solve quadratic equations by completing the square, factoring, and the quadratic formula..."
        }
    }
]

# ============================================
# EXTRACTION FUNCTION
# ============================================
def map_problems_to_standards(
        Unit6Textbook_pdf,
        algebra1Standards_pdf,
        dok_rubric_pdf,
        target_section,
        target_section_url,
        model_name="gemini-3.1-pro",
        max_retries=5):

    print("📖 Loading Unit 6 Textbook PDF...")
    with open(Unit6Textbook_pdf, "rb") as f:
        textbook_doc = types.Part.from_bytes(
            data=f.read(),
            mime_type="application/pdf"
        )

    print("📋 Loading Standards & Specifications PDF...")
    with open(algebra1Standards_pdf, "rb") as f:
        standards_doc = types.Part.from_bytes(
            data=f.read(),
            mime_type="application/pdf"
        )

    print("🎯 Loading DOK Rubric PDF...")
    with open(dok_rubric_pdf, "rb") as f:
        dok_doc = types.Part.from_bytes(
            data=f.read(),
            mime_type="application/pdf"
        )

    examples_formatted = json.dumps(textbook_problem_data, indent=4)

    prompt = f"""You are an expert curriculum specialist and psychometrician specializing in Webb's Depth of Knowledge (DOK) and South Carolina Algebra 1 standards alignment.

### MISSION:
Locate the section titled "{target_section}" in the attached Textbook PDF.
Extract EVERY SINGLE practice problem in this section from beginning to end without skipping any.

For each problem in section "{target_section}":
1. **Extract Problem Details:** Extract exact problem number, context/instructions, and exact problem text verbatim.
2. **Derive Solution:** Provide the textbook solution or derive the exact solution.
3. **Map SC Standard:** Match the problem to the most specific SC Algebra 1 standard indicator code from the Standards PDF.
4. **Copy Indicator Alignment:** Paraphrase or copy the official indicator description.
5. **Assign Depth of Knowledge (DOK):** Assign the exact Webb's Depth of Knowledge level ("1", "2", "3", or "4") as a string by evaluating the task's cognitive demand using the attached DOK Rubric and the standard's allowable DOK ranges:
   - **Level 1 (Recall):** Recall facts, terms, definitions, perform a simple 1-step algorithm, or evaluate basic expressions.
   - **Level 2 (Skills & Concepts):** Multi-step routine procedures, making decisions on problem-solving steps, organizing/comparing data, translating representations.
   - **Level 3 (Strategic Thinking):** Demands reasoning, non-routine planning, conjectures, justifying steps/answers with evidence.
   - **Level 4 (Extended Thinking):** Complex multi-step synthesis, mathematical modeling across domains over extended time.
6. **Set Metadata URL:** Set "source_url" to "https://openstax.org/books/algebra-1/pages/{target_section_url}".

### SCHEMA & PATTERN TO FOLLOW:
{examples_formatted}

### STRICT EXTRACTION RULES:
1. **EXHAUSTIVE EXTRACTION:** Do NOT truncate or stop early. Extract every problem in the section.
2. **VERBATIM:** Problem text and context must match character-for-character.
3. **LATEX NOTATION:** Format all mathematical formulas and expressions using proper LaTeX (e.g., (8k^2 - 3k + 14) -> (8k^{{2}} - 3k + 14)).
4. **DOK FIELD INTEGRITY:** Ensure every item contains the key `"depth_of_knowledge"` with a value of `"1"`, `"2"`, `"3"`, or `"4"`.
5. **OUTPUT FORMAT:** Return ONLY a valid JSON list of dictionaries adhering strictly to the schema keys.
"""

    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        max_output_tokens=9000,
    )

    contents = [
        prompt,
        textbook_doc,
        standards_doc,
        dok_doc
    ]

    for attempt in range(max_retries):
        try:
            print(f"\n🤖 Sending request to {model_name}...")
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config
            )
            return response.text

        except errors.ClientError as e:
            error_str = str(e)
            if "503" in error_str or "UNAVAILABLE" in error_str:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"⚠️ Service temporarily unavailable. Attempt {attempt + 1}/{max_retries} - Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    return "❌ Error: Service unavailable. Max retries exceeded."
            else:
                return f"❌ Error: {error_str}"

    return "❌ Error: Maximum retry attempts exceeded."

# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    target_section = "6.4.6 Practice"
    target_section_url = "6-4-6-practice"
    textbook_pdf = "Unit6Textbook.pdf"
    standards_pdf = "Mathematics Assessment Specifications for Teachers_Algebra Updates for 26-27.pdf"
    dok_rubric_pdf = "DOK_Math_levels.pdf"

    # Verify input files
    missing_files = [f for f in (textbook_pdf, standards_pdf, dok_rubric_pdf) if not Path(f).exists()]
    if missing_files:
        print(f"❌ Error: Missing required file(s): {', '.join(missing_files)}")
    else:
        print("=" * 60)
        print(f"🎯 EXTRACTING & CLASSIFYING PROBLEMS (WITH DOK): {target_section}")
        print("=" * 60)

        result = map_problems_to_standards(
            textbook_pdf,
            standards_pdf,
            dok_rubric_pdf,
            target_section,
            target_section_url
        )

        print("\n" + "=" * 60)
        print("🔍 VALIDATION & OUTPUT SAVING:")
        print("=" * 60)

        try:
            section_problems = json.loads(result)
            if isinstance(section_problems, list) and len(section_problems) > 0:
                print(f"✓ Successfully parsed {len(section_problems)} problem mappings.")

                required_keys = [
                    "book", "unit", "lesson", "block_code",
                    "section_title", "problem_number", "problem_context",
                    "problem_text", "depth_of_knowledge", "solution_text",
                    "mapped_standard", "extraction_metadata"
                ]

                first_problem = section_problems[0]
                missing_keys = [k for k in required_keys if k not in first_problem]

                if missing_keys:
                    print(f"⚠️ Warning: Missing keys in schema: {missing_keys}")
                else:
                    print("✓ All required fields (including 'depth_of_knowledge') present!")

                output_filename = f"{target_section.replace(' ', '_')}_problems.json"
                with open(output_filename, 'w', encoding="utf-8") as f:
                    json.dump(section_problems, f, indent=4)
                print(f"💾 Saved {len(section_problems)} problems with DOK to {output_filename}")
            else:
                print("⚠️ Output parsed, but is not a valid non-empty list.")

        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parse error: {e}\nRaw Response:\n{result}")
        except Exception as e:
            print(f"⚠️ Unexpected error: {e}")

        print("\n" + "=" * 60)
        print("✅ PROCESS COMPLETE")
        print("=" * 60)
