# AI Smart Study Assistant

A beginner-friendly Streamlit study application with four CrewAI specialists:
Explanation, Quiz, Evaluation, and Study Planner. The Study Assistant Coordinator
routes requests between them and passes useful results forward.

## What is saved

The app creates `database/study_plans.db` automatically. It stores one local
student profile, uploaded-PDF metadata, submitted quiz results, answer-evaluation
history, study plans, and completed task status. Uploaded PDF files are stored
separately in `uploads/`. Extracted PDF text is re-read from those files when the
app starts; it is not duplicated into SQLite.

This is a local, single-profile application, not an account system. Profile
details, answers, and study history remain on this computer. Protect the database,
uploaded PDFs, and `.env` as private data. They are excluded from Git by
`.gitignore`.

## Requirements

- Python 3.13 (the version used to validate this project)
- A cloud LLM model and API key supported by CrewAI/LiteLLM to use AI features

PDF upload, profile, history, and saved planner data use local files and SQLite.
AI agent requests require working cloud credentials and an internet connection.
When a provider request fails, the app shows a categorized SDK diagnostic with
the API key redacted; restart Streamlit after changing `.env` so the shared LLM
instance reloads its configuration.

## Installation on Windows

Open PowerShell in the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create your private environment file only if you do not already have one:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` locally and replace the example values with your own provider
settings. For the OpenAI example, create an API key in the OpenAI Platform at
<https://platform.openai.com/api-keys>, then use:

```dotenv
LLM_MODEL=groq/openai/gpt-oss-20b
GROQ_API_KEY=
LLM_BASE_URL=
```

This example uses GPT-4.1 mini. For another CrewAI/LiteLLM provider, use that provider's
`provider/model-name` format and its API key. Set `LLM_BASE_URL` only if your
provider requires a custom HTTPS endpoint. Never paste an API key into source
code, README files, or chat, and never commit `.env`. Restart Streamlit after
editing `.env`.

## Run the application

With the virtual environment active:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually
`http://localhost:8501`. On first startup, the app initializes its SQLite tables
and a default local student profile. Use **Student Profile** to update the
display name, study level, or institution.

## Use the application

1. Open **Upload Notes**, assign a subject, and upload a text-based PDF.
2. Use **Study Assistant** for a coordinated request, or open a specialist page.
3. Submit quiz answers to save the attempt. Multiple-choice quizzes are scored;
   written-question quizzes are recorded but are not automatically graded.
4. Evaluate written answers for practice feedback. These scores are not official
   university marks.
5. Create a timetable in **Study Planner** and use its checkboxes to save task
   completion. Dashboard study hours count completed study/revision tasks.
6. Review saved notes, quiz results, evaluations, and plans in **Student Profile**.

For Study Planner inputs, enter each subject and difficulty as
`Computer Networks | Hard` and each exam date as
`Computer Networks | 2027-01-03`. The Subjects field can be left blank when
subjects are listed in the topic entries. Existing detailed topic entries such
as `Biology | Cell structure | Hard` remain supported. Provide an exam date for
every subject being planned.

If a previously saved PDF is missing or damaged, its metadata remains visible.
Upload the PDF again to restore its use by AI agents.

## Validate the project

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The tests cover coordinator routing, all SQLite persistence categories, PDF
validation and filename handling, cloud-model configuration and safe
authentication-error handling, Study Planner parsing and agent inputs, and
sidebar navigation. They do not make real cloud-model requests.

Check installed dependency consistency:

```powershell
python -m pip check
```

The unit tests mock CrewAI responses and do not call a real cloud model. A live
AI response can only be verified after configuring valid credentials in `.env`.
