import os
import json
import csv
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "candidate_files.json"
PROMPT_FILE = BASE_DIR / "prompt.txt"
JD_FILE = BASE_DIR / "jd.txt"
OUTPUT_FILE = BASE_DIR / "top20_llm_reasoning.csv"

MODEL = "gemini-2.5-flash"
TOP_N = 20
BATCH_SIZE = 10


# --------------------------------------------------
# 2. CONNECT TO GEMINI
# --------------------------------------------------

load_dotenv(BASE_DIR / ".env")
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# 3. LOAD INPUT FILES
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    candidates = json.load(file)

if not isinstance(candidates, list):
    raise ValueError("candidate_files.json must contain a list of candidates.")

with open(PROMPT_FILE, "r", encoding="utf-8") as file:
    prompt_template = file.read()

with open(JD_FILE, "r", encoding="utf-8") as file:
    job_description = file.read().strip()

if not job_description or "PASTE THE FULL JOB DESCRIPTION HERE" in job_description:
    raise ValueError("Please add the full job description to jd.txt.")


# --------------------------------------------------
# 4. CHECK AND SELECT TOP CANDIDATES
# --------------------------------------------------

required_fields = ["Candidate ID", "Rank", "Final Score", "Tags"]

for row_number, candidate in enumerate(candidates, start=1):
    missing = [field for field in required_fields if field not in candidate]
    if missing:
        raise ValueError(f"Row {row_number} is missing fields: {missing}")

# Sort by rank and select the first 20 candidates.
top_candidates = sorted(
    candidates,
    key=lambda candidate: int(candidate["Rank"])
)[:TOP_N]

print(f"Candidates loaded: {len(candidates)}")
print(f"Candidates selected: {len(top_candidates)}")


# --------------------------------------------------
# 5. GENERATE REASONING FOR ONE BATCH
# --------------------------------------------------

def generate_reasoning(candidate_batch):
    """Ask Gemini to explain the evidence for each candidate in this batch."""

    prompt = prompt_template.replace(
        "{{JOB_DESCRIPTION}}", job_description
    ).replace(
        "{{CANDIDATES_JSON}}",
        json.dumps(candidate_batch, indent=2, ensure_ascii=False)
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={
            "temperature": 0.2,
            "response_mime_type": "application/json"
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return json.loads(response.text)


# --------------------------------------------------
# 6. PROCESS CANDIDATES IN BATCHES
# --------------------------------------------------

reasoning_by_id = {}
total_batches = (len(top_candidates) + BATCH_SIZE - 1) // BATCH_SIZE

for batch_index, start in enumerate(
    range(0, len(top_candidates), BATCH_SIZE), start=1
):
    batch_rows = top_candidates[start:start + BATCH_SIZE]

    # Send only the candidate ID and Tags text to Gemini.
    # Rank and score will be copied directly from the input file.
    candidate_batch = [
        {
            "candidate_id": str(candidate["Candidate ID"]),
            "candidate_text": str(candidate["Tags"] or "")
        }
        for candidate in batch_rows
    ]

    print(f"\nProcessing batch {batch_index}/{total_batches}...")

    try:
        result = generate_reasoning(candidate_batch)

        for item in result.get("candidates", []):
            candidate_id = str(item.get("candidate_id", "")).strip()
            reasoning = str(item.get("reasoning", "")).strip()

            # Save only IDs that belong to this batch.
            valid_ids = {row["candidate_id"] for row in candidate_batch}
            if candidate_id in valid_ids and reasoning:
                reasoning_by_id[candidate_id] = reasoning

        print("Batch completed.")

    except Exception as error:
        # Continue with the next batch; failed explanations remain blank.
        print(f"Batch {batch_index} failed: {error}")


# --------------------------------------------------
# 7. SAVE THE FINAL CSV
# --------------------------------------------------

output_columns = ["candidate_id", "rank", "score", "reasoning"]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=output_columns)
    writer.writeheader()

    for candidate in top_candidates:
        candidate_id = str(candidate["Candidate ID"])

        writer.writerow({
            "candidate_id": candidate_id,
            "rank": int(candidate["Rank"]),
            "score": float(candidate["Final Score"]),
            "reasoning": reasoning_by_id.get(candidate_id, "")
        })


# --------------------------------------------------
# 8. FINAL STATUS
# --------------------------------------------------

generated = sum(
    1 for candidate in top_candidates
    if reasoning_by_id.get(str(candidate["Candidate ID"]), "").strip()
)

print("\n------------------------------")
print("PROCESS COMPLETED")
print("------------------------------")
print(f"Selected candidates : {len(top_candidates)}")
print(f"Reasoning generated : {generated}")
print(f"Reasoning missing   : {len(top_candidates) - generated}")
print(f"Output file         : {OUTPUT_FILE}")
