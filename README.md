# INDIA.RUNS Candidate Ranking

This project is a candidate ranking and explanation pipeline built for the INDIA.RUNS AI Hiring Challenge. It scores candidate profiles against a job description, then uses Google's Gemini API to write a short, evidence-based explanation for each of the top 20 candidates. The explanations describe how each candidate's profile text relates to the job description. They never change a rank or score, and they do not recommend hiring or rejection.

The work is split into two stages. The first stage is a Google Colab notebook that builds profile text for each candidate, computes a rule-based score and an embedding similarity score, and ranks the candidates. The second stage is `main.py`, which reads a ranked candidate file and adds Gemini-generated reasoning for the top 20 candidates. The two stages are linked by the ranked candidate file.

## Repository Contents

| File | Description |
|---|---|
| `indiaruns__5_.ipynb` | Colab notebook for profile extraction, rule-based scoring, and embedding similarity |
| `main.py` | Selects the top 20 ranked candidates, requests explanations from Gemini in batches, and writes the results to CSV |
| `prompt.txt` | Prompt template containing the `{{JOB_DESCRIPTION}}` and `{{CANDIDATES_JSON}}` placeholders |
| `jd.txt` | Job description read by `main.py`. The shipped file is a placeholder and must be replaced |
| `candidate_files_df.csv` | Ranked candidate file with 100 rows and the columns `Candidate ID`, `Rank`, `Final Score`, and `Tags` |
| `requirements.txt` | Python packages required by `main.py` |

## Stage 1: Candidate Ranking (Notebook)

The notebook runs in Google Colab. It reads the job description from a Word document and candidate records from a JSON Lines file, both stored in Google Drive under `/content/drive/MyDrive/india_runs/`. The notebook output shows that the source file contains 100,000 candidate records. Each record includes a profile (headline, summary, years of experience, current title, and current company) and a list of skills. The notebook combines these fields into one lowercase text value named `tags`.

Each candidate receives a rule-based score built from four components. The final rule score is calculated as 0.40 × skill score + 0.38 × experience score + 0.20 × title score + 0.02 × company score.

| Component | Rule | Weight |
|---|---|---|
| Skill score | One point for each of 15 target keywords found in `tags`: python, llm, nlp, embedding, retrieval, vector, faiss, pinecone, qdrant, milvus, ranking, recommendation, machine learning, deep learning, rag. Matching is substring-based. | 0.40 |
| Experience score | 10 for 5 to 9 years, 7 for 4 to 12 years, 3 for any other numeric value, and 0 if the value is not numeric | 0.38 |
| Title score | 10 if the current title contains ai engineer, ml engineer, machine learning engineer, data scientist, or nlp engineer; otherwise 0 | 0.20 |
| Company score | 10 if the current company contains google, meta, microsoft, amazon, apple, netflix, openai, anthropic, hugging face, or nvidia; otherwise 0 | 0.02 |

The notebook also computes semantic similarity with the `sentence-transformers/all-MiniLM-L6-v2` model. The job description and each non-empty `tags` value are encoded as normalized embeddings, and candidates are ordered by cosine similarity to the job description.

## Stage 2: Explanations (main.py)

`main.py` loads the ranked candidate file, checks that each record contains `Candidate ID`, `Rank`, `Final Score`, and `Tags`, and selects the 20 candidates with the lowest `Rank` values. It then sends those candidates to the `gemini-2.5-flash` model in batches of 10.

For each candidate, only the Candidate ID and the Tags text are sent to the model. Rank and score are copied directly from the input file, so the model cannot alter them. Requests use a temperature of 0.2 and ask for JSON output. Each returned explanation is matched to its candidate, and any result for an ID outside the current batch is discarded. If a batch fails, for example because the API call errors or the response is not valid JSON, the script prints the error, continues with the next batch, and leaves the reasoning blank for that batch's candidates.

### Setup

Install the dependencies from the project folder:

```bash
pip install -r requirements.txt
```

Create a file named `.env` in the same folder as `main.py` and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

Add `.env` to `.gitignore` so the key is never committed.

### Preparing the Inputs

`main.py` reads `candidate_files.json`, but the repository provides `candidate_files_df.csv`. Convert the CSV to a JSON list of records before running the script:

```bash
python -c "import pandas as pd; pd.read_csv('candidate_files_df.csv').to_json('candidate_files.json', orient='records', indent=2, force_ascii=False)"
```

Replace the contents of `jd.txt` with the full job description. The shipped file contains placeholder text, and the script's placeholder check looks for different wording, so it will not stop the run if the placeholder is left in place.

### Running

```bash
python main.py
```

The script prints the number of candidates loaded and selected, the progress of each batch, and a final summary showing how many explanations were generated and how many are missing. It then writes `top20_llm_reasoning.csv` to the project folder.

### Output

The output file contains one row for each selected candidate.

| Column | Description |
|---|---|
| `candidate_id` | Candidate ID from the input file |
| `rank` | Rank from the input file |
| `score` | Final Score from the input file |
| `reasoning` | A three to four sentence explanation from Gemini, or a blank value if the batch failed |

The file is written as UTF-8 with a byte-order mark so that it opens cleanly in Excel.

## Prompt

`prompt.txt` instructs the model to explain how each candidate's evidence matches the job description. The model must use only the supplied text and must not invent skills, experience, employers, or production claims. It must not change rank or score, and it must not recommend hiring or rejection. Each explanation is three to four concise, professional sentences. The model returns JSON in this form:

```json
{"candidates": [{"candidate_id": "...", "reasoning": "..."}]}
```

## Known Limitations

| Area | Issue |
|---|---|
| Input file | `main.py` reads `candidate_files.json`, but the repository provides `candidate_files_df.csv`. Convert the file as shown above. |
| Placeholder check | `main.py` looks for the text "PASTE THE FULL JOB DESCRIPTION HERE", but the placeholder in `jd.txt` says "COMPLETE", so an unreplaced placeholder is not detected. |
| 60% selection step | The notebook selects the top 20 candidates first and then applies the 60% cut to that list, so the step returns 20 candidates rather than 60% of the dataset. |
| Similarity results | The similarity cell was interrupted during encoding, so the saved notebook has no completed similarity ranking. |
| Combined ranking | The notebook header describes a hybrid model, but no cell combines the rule-based score with the similarity score. |
| Origin of the ranked file | No code in this repository produces the rank and Final Score values in `candidate_files_df.csv`. |
| Dependencies | `requirements.txt` lists pandas, which `main.py` does not import. The notebook also relies on python-docx, sentence-transformers, scikit-learn, numpy, and chromadb, none of which are listed. The notebook installs chromadb, but no later cell uses it. |
| Environment | The notebook uses Colab and Google Drive paths, so it needs path changes to run elsewhere. |

## Data and Privacy

The candidate file contains profile text for each candidate, identified by candidate ID. When `main.py` runs, the Tags text for the selected candidates is sent to the Gemini API. Review Google's terms for that API and the challenge rules before running the script on real candidate data. The notebook's saved outputs also include sample candidate records from the source dataset. Clear those outputs before publishing the notebook, and confirm that you have permission to publish the data file.
