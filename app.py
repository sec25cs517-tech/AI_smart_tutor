import uuid
from datetime import date
from pathlib import Path

import streamlit as st

from utils.pdf_utils import (
    PdfUploadError,
    extract_pdf_text,
    get_pdf_sha256,
    save_pdf,
)
from utils.app_store import (
    StudyDataStoreError,
    ensure_local_student,
    find_uploaded_note,
    get_activity_summary,
    get_student_profile,
    initialize_database,
    list_evaluation_history,
    list_quiz_history,
    list_uploaded_notes,
    save_evaluation_result,
    save_quiz_result,
    save_student_profile,
    save_uploaded_note,
)


def _restore_uploaded_documents(student_id: str) -> list[dict]:
    """Reload note metadata and extract text from the saved PDF files."""
    documents = []
    for note in list_uploaded_notes(student_id):
        stored_path = Path(note["stored_path"])
        extracted_text = ""
        load_error = None
        try:
            if not stored_path.is_file():
                raise PdfUploadError(
                    "The saved PDF file is missing. Upload the PDF again to use it."
                )
            file_bytes = stored_path.read_bytes()
            if get_pdf_sha256(file_bytes) != note["sha256"]:
                raise PdfUploadError(
                    "The saved PDF no longer matches its recorded fingerprint. "
                    "Upload the original again to use it."
                )
            extracted_text, page_count = extract_pdf_text(
                stored_path.name,
                file_bytes,
            )
            if page_count != note["page_count"]:
                raise PdfUploadError(
                    "The saved PDF page count differs from its stored metadata."
                )
        except (OSError, PdfUploadError) as error:
            load_error = str(error)

        documents.append(
            {
                "note_id": note["id"],
                "file_name": note["file_name"],
                "subject": note["subject"],
                "page_count": note["page_count"],
                "text": extracted_text,
                "sha256": note["sha256"],
                "stored_path": note["stored_path"],
                "uploaded_at": note["uploaded_at"],
                "load_error": load_error,
            }
        )
    return documents


def _load_student_documents(student_id: str) -> list[dict]:
    """Restore PDFs from SQLite and migrate any notes held by an older session."""
    previous_documents = st.session_state.get("uploaded_documents", [])
    for document in previous_documents:
        required_fields = (
            "file_name",
            "stored_path",
            "subject",
            "page_count",
            "sha256",
        )
        if not all(document.get(field) for field in required_fields):
            continue
        saved_note = find_uploaded_note(
            sha256=document["sha256"],
            subject=document["subject"],
            student_id=student_id,
        )
        if saved_note is None:
            saved_note = save_uploaded_note(
                file_name=document["file_name"],
                stored_path=document["stored_path"],
                subject=document["subject"],
                page_count=document["page_count"],
                sha256=document["sha256"],
                student_id=student_id,
            )
        document["note_id"] = saved_note["id"]

    restored_documents = _restore_uploaded_documents(student_id)
    previous_by_key = {
        (item.get("sha256"), item.get("subject", "").casefold()): item
        for item in previous_documents
    }
    for document in restored_documents:
        previous = previous_by_key.get(
            (document["sha256"], document["subject"].casefold())
        )
        if previous is not None and previous.get("text"):
            document["text"] = previous["text"]
    return restored_documents


# Set the browser tab and use the wide layout for dashboard cards.
st.set_page_config(
    page_title="AI Smart Study Assistant",
    page_icon=":material/school:",
    layout="wide",
)

# Apply the requested dark navy and purple visual theme.
st.html(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(104, 67, 210, 0.16), transparent 34%),
            #0b0d1b;
        color: #f3f2fb;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #101226;
        border-right: 1px solid rgba(174, 160, 255, 0.12);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #a9acc5;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        min-height: 132px;
        padding: 1.15rem 1.2rem;
        border: 1px solid rgba(174, 160, 255, 0.18);
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(30, 32, 58, 0.96), rgba(20, 22, 42, 0.96));
    }

    [data-testid="stMetricLabel"] {
        color: #b7b8d0;
    }

    [data-testid="stMetricValue"] {
        color: #faf9ff;
    }

    [data-testid="stButton"] > button {
        min-height: 2.8rem;
        border-radius: 12px;
        font-weight: 600;
        transition: border-color 150ms ease, transform 150ms ease;
    }

    [data-testid="stButton"] > button:hover {
        border-color: #9a7cff;
        transform: translateY(-1px);
    }

    .st-key-quick_upload button {
        border: 1px solid rgba(184, 164, 255, 0.4) !important;
        background: linear-gradient(100deg, #7655d2, #5e41b6) !important;
        color: #ffffff !important;
    }

    .st-key-quick_tutor button {
        border: 1px solid rgba(174, 160, 255, 0.3) !important;
        background: rgba(36, 34, 68, 0.9) !important;
        color: #e7e1ff !important;
    }

    [data-testid="stSidebar"] .st-key-nav_dashboard button,
    [data-testid="stSidebar"] .st-key-nav_upload_notes button,
    [data-testid="stSidebar"] .st-key-nav_ai_tutor button,
    [data-testid="stSidebar"] .st-key-nav_quiz_generator button,
    [data-testid="stSidebar"] .st-key-nav_answer_evaluation button,
    [data-testid="stSidebar"] .st-key-nav_study_planner button,
    [data-testid="stSidebar"] .st-key-nav_study_assistant button,
    [data-testid="stSidebar"] .st-key-nav_student_profile button {
        justify-content: flex-start;
        border-color: transparent;
        background: transparent;
        color: #c8c8dc;
        text-align: left;
    }

    [data-testid="stSidebar"] .st-key-nav_dashboard button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_upload_notes button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_ai_tutor button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_quiz_generator button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_answer_evaluation button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_study_planner button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_study_assistant button[kind="primary"],
    [data-testid="stSidebar"] .st-key-nav_student_profile button[kind="primary"] {
        border-color: rgba(159, 126, 255, 0.38);
        background: linear-gradient(100deg, #6845c6, #5035a6);
        color: #ffffff;
    }

    [data-testid="stSidebar"] .st-key-nav_dashboard button:hover,
    [data-testid="stSidebar"] .st-key-nav_upload_notes button:hover,
    [data-testid="stSidebar"] .st-key-nav_ai_tutor button:hover,
    [data-testid="stSidebar"] .st-key-nav_quiz_generator button:hover,
    [data-testid="stSidebar"] .st-key-nav_answer_evaluation button:hover,
    [data-testid="stSidebar"] .st-key-nav_study_planner button:hover,
    [data-testid="stSidebar"] .st-key-nav_study_assistant button:hover,
    [data-testid="stSidebar"] .st-key-nav_student_profile button:hover {
        background: rgba(128, 99, 208, 0.2);
        transform: none;
    }

    [data-testid="stSidebar"] .st-key-nav_dashboard button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_upload_notes button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_ai_tutor button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_quiz_generator button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_answer_evaluation button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_study_planner button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_study_assistant button[kind="primary"]:hover,
    [data-testid="stSidebar"] .st-key-nav_student_profile button[kind="primary"]:hover {
        background: linear-gradient(100deg, #7655d2, #5e41b6);
    }

    [data-testid="stAlert"] {
        border: 1px solid rgba(174, 160, 255, 0.18);
        border-radius: 14px;
        background: rgba(30, 32, 58, 0.72);
    }

    .welcome-card {
        padding: clamp(1.5rem, 4vw, 2.6rem);
        border: 1px solid rgba(184, 164, 255, 0.24);
        border-radius: 24px;
        background:
            radial-gradient(ellipse at 85% 20%, rgba(156, 106, 255, 0.3), transparent 38%),
            linear-gradient(125deg, #211d43, #171a35 70%);
        box-shadow: 0 18px 55px rgba(0, 0, 0, 0.18);
    }

    .welcome-eyebrow {
        margin: 0 0 0.8rem;
        color: #c7b9ff;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }

    .welcome-title {
        margin: 0;
        color: #fbfaff;
        font-size: clamp(1.8rem, 4vw, 2.7rem);
        font-weight: 750;
        line-height: 1.15;
    }

    .welcome-copy {
        max-width: 650px;
        margin: 0.9rem 0 0;
        color: #c6c5dc;
        font-size: 1rem;
        line-height: 1.65;
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.2rem;
        }

        [data-testid="stMetric"] {
            min-height: auto;
        }
    }
    </style>
    """
)

PAGES = (
    "Dashboard",
    "Study Assistant",
    "Upload Notes",
    "AI Tutor",
    "Quiz Generator",
    "Answer Evaluation",
    "Study Planner",
    "Student Profile",
)
PAGE_ICONS = {
    "Dashboard": ":material/dashboard:",
    "Study Assistant": ":material/hub:",
    "Upload Notes": ":material/upload_file:",
    "AI Tutor": ":material/auto_awesome:",
    "Quiz Generator": ":material/quiz:",
    "Answer Evaluation": ":material/rate_review:",
    "Study Planner": ":material/calendar_month:",
    "Student Profile": ":material/account_circle:",
}

# Keep the selected section when Streamlit reruns after a click.
st.session_state.setdefault("active_page", "Dashboard")
if not st.session_state.get("database_initialized"):
    try:
        initialize_database()
        student_id = ensure_local_student()
        st.session_state["student_id"] = student_id
        st.session_state["uploaded_documents"] = _load_student_documents(student_id)
        st.session_state["subjects"] = sorted(
            {document["subject"] for document in st.session_state["uploaded_documents"]}
        )
        st.session_state["database_initialized"] = True
    except StudyDataStoreError as error:
        st.error(f"Could not initialize the local study database: {error}")
        st.stop()
st.session_state.setdefault("active_quiz", None)
st.session_state.setdefault("coordinated_result", None)
st.session_state.setdefault("quiz_submitted", False)
st.session_state.setdefault("quiz_answers", [])
st.session_state.setdefault("quiz_score", None)
st.session_state.setdefault("active_evaluation", None)
st.session_state.setdefault("selected_study_plan_id", None)
st.session_state.setdefault("planner_progress_error", None)


def select_page(page_name: str) -> None:
    """Remember the page selected from the sidebar or a dashboard shortcut."""
    st.session_state["active_page"] = page_name


def render_sidebar() -> None:
    """Show the app brand and section-navigation buttons."""
    with st.sidebar:
        st.markdown("## :material/school: Study space")
        st.caption("AI Smart Study Assistant")
        st.markdown("#### Your workspace")

        for page_name in PAGES:
            page_key = page_name.lower().replace(" ", "_")
            st.button(
                page_name,
                key=f"nav_{page_key}",
                icon=PAGE_ICONS[page_name],
                type=(
                    "primary"
                    if st.session_state["active_page"] == page_name
                    else "secondary"
                ),
                on_click=select_page,
                args=(page_name,),
                width="stretch",
            )

        st.write("")
        st.caption("Coordinate all four study agents in one learning workflow.")


def render_dashboard() -> None:
    """Render the welcome panel, empty-state metrics, and recent activity."""
    st.html(
        """
        <section class="welcome-card">
            <p class="welcome-eyebrow">Your personal learning workspace</p>
            <h1 class="welcome-title">Make every study session count.</h1>
            <p class="welcome-copy">
                Organize your notes, explore topics, and plan your learning.
                Your dashboard will fill in as you start using the assistant.
            </p>
        </section>
        """
    )

    with st.container(horizontal=True):
        st.button(
            "Upload notes",
            key="quick_upload",
            icon=":material/upload_file:",
            type="primary",
            on_click=select_page,
            args=("Upload Notes",),
        )
        st.button(
            "Explore AI tutor",
            key="quick_tutor",
            icon=":material/auto_awesome:",
            on_click=select_page,
            args=("AI Tutor",),
        )

    st.subheader("Your overview", icon=":material/insights:")
    try:
        activity = get_activity_summary(st.session_state["student_id"])
    except StudyDataStoreError as error:
        st.error(str(error))
        activity = None

    metric_columns = st.columns(4)
    metric_details = (
        (
            "Total subjects",
            str(activity["subject_count"]) if activity else "Unavailable",
            (
                "Subjects with uploaded notes"
                if activity and activity["subject_count"]
                else "No saved subjects yet" if activity else "Database unavailable"
            ),
        ),
        (
            "Notes uploaded",
            str(activity["notes_count"]) if activity else "Unavailable",
            (
                "Saved PDF records"
                if activity and activity["notes_count"]
                else "No PDFs uploaded yet" if activity else "Database unavailable"
            ),
        ),
        (
            "Quizzes completed",
            str(activity["quizzes_count"]) if activity else "Unavailable",
            (
                "Submitted quiz attempts"
                if activity and activity["quizzes_count"]
                else "No quiz history yet" if activity else "Database unavailable"
            ),
        ),
        (
            "Study hours",
            f"{activity['study_hours']:.1f} h" if activity else "Unavailable",
            (
                "Time from completed study tasks"
                if activity else "Database unavailable"
            ),
        ),
    )

    for column, (label, value, detail) in zip(metric_columns, metric_details):
        with column:
            st.metric(label, value, border=True)
            st.caption(detail)

    st.subheader("Recent activity", icon=":material/history:")
    with st.container(border=True):
        recent_documents = st.session_state["uploaded_documents"][:3]
        if not recent_documents:
            st.info(
                "No activity yet. Upload notes or start a study session to see "
                "your activity here.",
                icon=":material/inbox:",
            )
        else:
            for document in recent_documents:
                st.markdown(":material/upload_file: **PDF uploaded**")
                st.write(document["file_name"])
                st.caption(
                    f"{document['subject']} · {document['page_count']} pages"
                )


def render_upload_notes() -> None:
    """Collect a PDF and subject, then save and display its extracted text."""
    st.title("Upload notes", icon=":material/upload_file:")
    st.write("Choose a PDF and assign it to a subject.")

    subject_options = ["Add a new subject", *st.session_state["subjects"]]
    selected_subject = st.selectbox(
        "Subject",
        subject_options,
        key="upload_subject_choice",
    )
    if selected_subject == "Add a new subject":
        subject_name = st.text_input(
            "New subject name",
            placeholder="For example: Biology",
            key="new_subject_name",
        ).strip()
    else:
        subject_name = selected_subject

    uploaded_file = st.file_uploader(
        "Select a PDF file",
        type=["pdf"],
        help="The PDF will be saved in the project's uploads folder.",
        key="notes_pdf",
    )

    if uploaded_file is not None:
        st.write("Selected file:", uploaded_file.name)

    upload_clicked = st.button(
        "Upload and extract text",
        key="process_notes_upload",
        icon=":material/upload_file:",
        type="primary",
        disabled=uploaded_file is None or not subject_name,
    )

    if upload_clicked and uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        try:
            extracted_text, page_count = extract_pdf_text(
                uploaded_file.name,
                file_bytes,
            )
            content_hash = get_pdf_sha256(file_bytes)
            existing_document = next(
                (
                    document
                    for document in st.session_state["uploaded_documents"]
                    if document["sha256"] == content_hash
                    and document["subject"] == subject_name
                ),
                None,
            )
            existing_note = find_uploaded_note(
                sha256=content_hash,
                subject=subject_name,
                student_id=st.session_state["student_id"],
            )

            if existing_document is not None or existing_note is not None:
                st.info(
                    "This PDF is already saved under that subject.",
                    icon=":material/info:",
                )
            else:
                stored_path = save_pdf(uploaded_file.name, file_bytes)
                try:
                    note = save_uploaded_note(
                        file_name=uploaded_file.name,
                        stored_path=str(stored_path.resolve()),
                        subject=subject_name,
                        page_count=page_count,
                        sha256=content_hash,
                        student_id=st.session_state["student_id"],
                    )
                except StudyDataStoreError as error:
                    try:
                        stored_path.unlink()
                    except OSError as cleanup_error:
                        st.error(
                            f"{error} The newly saved PDF could not be removed "
                            f"after the database failure: {cleanup_error}"
                        )
                    else:
                        st.error(str(error))
                    return

                document = {
                    "note_id": note["id"],
                    "file_name": uploaded_file.name,
                    "subject": subject_name,
                    "page_count": page_count,
                    "text": extracted_text,
                    "sha256": content_hash,
                    "stored_path": str(stored_path),
                    "uploaded_at": note["uploaded_at"],
                    "load_error": None,
                }
                st.session_state["uploaded_documents"].insert(0, document)

                if subject_name not in st.session_state["subjects"]:
                    st.session_state["subjects"].append(subject_name)

                st.success(
                    f"PDF uploaded successfully. Extracted text from "
                    f"{page_count} page(s)."
                )
        except PdfUploadError as error:
            st.error(f"Could not process the selected PDF: {error}")
        except OSError as error:
            st.error(f"Could not save the selected PDF: {error}")
        except StudyDataStoreError as error:
            st.error(str(error))

    uploaded_documents = st.session_state["uploaded_documents"]
    if uploaded_documents:
        st.subheader("Most recent upload", icon=":material/description:")
        latest_document = uploaded_documents[0]
        with st.container(border=True):
            st.write(latest_document["file_name"])
            st.caption(
                f"Subject: {latest_document['subject']} · "
                f"{latest_document['page_count']} page(s)"
            )
            if latest_document.get("load_error"):
                st.warning(latest_document["load_error"])
            st.text_area(
                "Extracted text",
                value=latest_document["text"],
                height=320,
                disabled=True,
                key=f"extracted_text_{Path(latest_document['stored_path']).name}",
            )

        if len(uploaded_documents) > 1:
            with st.expander(
                f"Previously uploaded PDFs ({len(uploaded_documents) - 1})",
                icon=":material/folder_open:",
            ):
                for document in uploaded_documents[1:]:
                    st.write(document["file_name"])
                    st.caption(
                        f"Subject: {document['subject']} · "
                        f"{document['page_count']} page(s)"
                    )
                    if document.get("load_error"):
                        st.warning(document["load_error"])
                    st.text_area(
                        f"Extracted text from {document['file_name']}",
                        value=document["text"],
                        height=220,
                        disabled=True,
                        key=f"extracted_text_{Path(document['stored_path']).name}",
                    )


def render_ai_tutor() -> None:
    """Explain a student question using a selected uploaded PDF."""
    # CrewAI is imported only when the student opens the tutor page.
    from agents.explanation_agent import ExplanationAgentError, explain_topic

    st.title("AI tutor", icon=":material/auto_awesome:")
    st.write("Ask about a topic from one of your uploaded study materials.")
    st.caption(
        "The tutor uses the selected PDF as its only factual source and will "
        "identify information that the material does not provide."
    )
    st.caption(
        "When you submit a question, its text and the selected PDF's extracted "
        "text are sent to the configured cloud provider."
    )

    uploaded_documents = [
        document
        for document in st.session_state["uploaded_documents"]
        if document.get("text")
    ]
    selected_document = None
    if not uploaded_documents:
        st.info(
            "Upload and extract a readable PDF in Upload Notes before asking a "
            "question. If a saved PDF could not be reopened, upload it again."
        )
    else:
        documents_by_path = {
            document["stored_path"]: document for document in uploaded_documents
        }
        selected_path = st.selectbox(
            "Study material",
            options=list(documents_by_path),
            format_func=lambda path: (
                f"{documents_by_path[path]['subject']} — "
                f"{documents_by_path[path]['file_name']}"
            ),
            key="tutor_source_path",
        )
        selected_document = documents_by_path[selected_path]

    topic = st.text_area(
        "What would you like to understand?",
        placeholder="For example: explain photosynthesis in simple terms",
        key="tutor_question",
    ).strip()
    exam_style = st.checkbox(
        "Format this as a university exam-style answer",
        key="tutor_exam_style",
    )

    request_key = None
    if selected_document is not None:
        request_key = (
            selected_document["stored_path"],
            topic,
            exam_style,
        )

    st.session_state.setdefault("tutor_explanation", "")
    st.session_state.setdefault("tutor_request_key", None)
    if st.session_state["tutor_request_key"] != request_key:
        st.session_state["tutor_explanation"] = ""
        st.session_state["tutor_request_key"] = request_key

    explain_clicked = st.button(
        "Explain from study material",
        key="ask_tutor",
        icon=":material/send:",
        type="primary",
        disabled=selected_document is None or not topic,
    )
    if explain_clicked and selected_document is not None:
        try:
            with st.spinner("Reading your study material..."):
                explanation = explain_topic(
                    topic=topic,
                    study_material=selected_document["text"],
                    exam_style=exam_style,
                )
            st.session_state["tutor_explanation"] = explanation
        except ExplanationAgentError as error:
            st.error(str(error))

    if st.session_state["tutor_explanation"]:
        st.subheader("Explanation", icon=":material/menu_book:")
        st.markdown(st.session_state["tutor_explanation"])


def _render_active_quiz(quiz: dict) -> None:
    """Collect quiz answers and reveal the answer key after submission."""
    questions = quiz["questions"]
    is_multiple_choice = quiz["question_type"] == "Multiple-choice questions"

    st.subheader("Your quiz", icon=":material/quiz:")
    st.caption(
        f"{quiz['difficulty']} difficulty · {quiz['question_type']} · "
        f"{len(questions)} questions"
    )

    answers = []
    with st.form(f"quiz_answers_{quiz['id']}"):
        for question_index, question in enumerate(questions):
            st.markdown(f"**{question_index + 1}. {question['prompt']}**")
            if is_multiple_choice:
                answer = st.radio(
                    "Choose one answer",
                    options=range(4),
                    format_func=lambda option, choices=question["options"]: (
                        choices[option]
                    ),
                    index=None,
                    key=f"quiz_choice_{quiz['id']}_{question_index}",
                )
            else:
                answer = st.text_area(
                    "Your answer",
                    key=f"quiz_written_answer_{quiz['id']}_{question_index}",
                )
            answers.append(answer)

        submitted = st.form_submit_button(
            "Submit answers",
            icon=":material/check_circle:",
            type="primary",
            key="submit_quiz_answers",
        )

    if submitted:
        has_unanswered_questions = any(
            answer is None or (isinstance(answer, str) and not answer.strip())
            for answer in answers
        )
        if has_unanswered_questions:
            st.warning("Answer every question before submitting.")
        else:
            st.session_state["quiz_answers"] = answers
            st.session_state["quiz_submitted"] = True
            if is_multiple_choice:
                score = sum(
                    answer == question["correct_option"]
                    for answer, question in zip(answers, questions)
                )
                st.session_state["quiz_score"] = score
            else:
                st.session_state["quiz_score"] = None
            try:
                save_quiz_result(
                    source_file_name=quiz["source"],
                    question_type=quiz["question_type"],
                    difficulty=quiz["difficulty"],
                    questions=questions,
                    answers=answers,
                    score=st.session_state["quiz_score"],
                    student_id=st.session_state["student_id"],
                    note_id=quiz.get("note_id"),
                )
            except StudyDataStoreError as error:
                st.error(
                    f"Your quiz was scored, but its result could not be saved: {error}"
                )

    if not st.session_state["quiz_submitted"]:
        return

    submitted_answers = st.session_state["quiz_answers"]
    if is_multiple_choice:
        score = st.session_state["quiz_score"]
        percentage = round(score / len(questions) * 100)
        st.metric("Quiz score", f"{score} / {len(questions)}", f"{percentage}%")
        for question_index, question in enumerate(questions):
            correct_option = question["correct_option"]
            correct_answer = question["options"][correct_option]
            if submitted_answers[question_index] == correct_option:
                st.success(f"Question {question_index + 1}: Correct")
            else:
                st.error(
                    f"Question {question_index + 1}: The correct answer is "
                    f"{correct_answer}."
                )
            st.write(f"**Why:** {question['explanation']}")
    else:
        st.info(
            "Written answers are not automatically graded here. Compare your "
            "response with the reference answer. For rubric-based feedback, "
            "submit it in Answer Evaluation with the relevant question and notes."
        )
        for question_index, question in enumerate(questions):
            with st.container(border=True):
                st.markdown(f"**Question {question_index + 1}**")
                st.write(f"Your answer: {submitted_answers[question_index]}")
                st.markdown("**Reference answer**")
                st.markdown(question["reference_answer"])
                st.write(f"**Why:** {question['explanation']}")


def render_quiz_generator() -> None:
    """Generate questions from a selected uploaded PDF and let students answer."""
    from agents.quiz_agent import (
        DIFFICULTIES,
        QUIZ_FORMATS,
        QuizAgentError,
        generate_quiz,
    )

    st.title("Quiz generator", icon=":material/quiz:")
    st.write("Build a practice quiz from one of your uploaded study materials.")
    st.caption(
        "The selected PDF's extracted text is sent to your configured cloud "
        "provider when you generate questions."
    )
    st.caption(
        "Multiple-choice quizzes are auto-scored. Written questions show a "
        "reference answer but are not automatically graded."
    )

    uploaded_documents = [
        document
        for document in st.session_state["uploaded_documents"]
        if document.get("text")
    ]
    if not uploaded_documents:
        st.info(
            "Upload and extract a readable PDF in Upload Notes before creating a "
            "quiz. If a saved PDF could not be reopened, upload it again."
        )
        return

    documents_by_path = {
        document["stored_path"]: document for document in uploaded_documents
    }
    with st.form("quiz_setup"):
        selected_path = st.selectbox(
            "Study material",
            options=list(documents_by_path),
            format_func=lambda path: (
                f"{documents_by_path[path]['subject']} — "
                f"{documents_by_path[path]['file_name']}"
            ),
            key="quiz_source_path",
        )
        question_type = st.selectbox(
            "Question format",
            options=QUIZ_FORMATS,
            key="quiz_format",
        )
        difficulty = st.selectbox(
            "Difficulty",
            options=DIFFICULTIES,
            index=1,
            key="quiz_difficulty",
        )
        question_count = st.number_input(
            "Number of questions",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="quiz_question_count",
        )
        generate_clicked = st.form_submit_button(
            "Generate quiz",
            icon=":material/auto_awesome:",
            type="primary",
            key="generate_quiz",
        )

    if generate_clicked:
        selected_document = documents_by_path[selected_path]
        st.session_state["active_quiz"] = None
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_answers"] = []
        st.session_state["quiz_score"] = None
        try:
            with st.spinner("Creating questions from your notes..."):
                questions = generate_quiz(
                    study_material=selected_document["text"],
                    question_type=question_type,
                    difficulty=difficulty,
                    question_count=question_count,
                )
            st.session_state["active_quiz"] = {
                "id": uuid.uuid4().hex,
                "source": selected_document["file_name"],
                "note_id": selected_document.get("note_id"),
                "question_type": question_type,
                "difficulty": difficulty,
                "questions": questions,
            }
        except QuizAgentError as error:
            st.error(str(error))

    active_quiz = st.session_state["active_quiz"]
    if active_quiz is not None:
        st.caption(f"Questions based on: {active_quiz['source']}")
        _render_active_quiz(active_quiz)


def render_answer_evaluation() -> None:
    """Evaluate a written response and display its practice rubric."""
    from agents.evaluation_agent import (
        ANSWER_TYPES,
        EvaluationAgentError,
        evaluate_answer,
    )

    st.title("Answer evaluation", icon=":material/rate_review:")
    st.write("Compare your written answer with a relevant uploaded study PDF.")
    st.caption(
        "This AI-generated practice score is for self-study only; it is not an "
        "official university mark."
    )
    st.caption(
        "Your question, answer, and the selected PDF's extracted text are sent "
        "to your configured cloud provider for evaluation."
    )

    uploaded_documents = [
        document
        for document in st.session_state["uploaded_documents"]
        if document.get("text")
    ]
    if not uploaded_documents:
        st.info(
            "Upload and extract a readable PDF in Upload Notes before evaluating "
            "an answer. If a saved PDF could not be reopened, upload it again."
        )
        return

    documents_by_path = {
        document["stored_path"]: document for document in uploaded_documents
    }
    with st.form("evaluation_form"):
        selected_path = st.selectbox(
            "Study material",
            options=list(documents_by_path),
            format_func=lambda path: (
                f"{documents_by_path[path]['subject']} — "
                f"{documents_by_path[path]['file_name']}"
            ),
            key="evaluation_source_path",
        )
        question = st.text_area(
            "Question you are answering",
            key="evaluation_question",
        )
        answer_type = st.selectbox(
            "Answer type",
            options=ANSWER_TYPES,
            key="evaluation_answer_type",
        )
        student_answer = st.text_area(
            "Your written answer",
            key="student_answer",
        )
        submitted = st.form_submit_button(
            "Evaluate answer",
            icon=":material/check_circle:",
            type="primary",
            key="evaluate_answer",
        )

    if submitted:
        selected_document = documents_by_path[selected_path]
        st.session_state["active_evaluation"] = None
        try:
            with st.spinner("Comparing your answer with the study material..."):
                evaluation = evaluate_answer(
                    study_material=selected_document["text"],
                    question=question,
                    student_answer=student_answer,
                    answer_type=answer_type,
                )
            st.session_state["active_evaluation"] = {
                "source": selected_document["file_name"],
                "note_id": selected_document.get("note_id"),
                "question": question.strip(),
                "student_answer": student_answer.strip(),
                **evaluation,
            }
            try:
                save_evaluation_result(
                    source_file_name=selected_document["file_name"],
                    question=question,
                    student_answer=student_answer,
                    evaluation=evaluation,
                    student_id=st.session_state["student_id"],
                    note_id=selected_document.get("note_id"),
                )
            except StudyDataStoreError as error:
                st.error(
                    "Your feedback is available, but its history could not be saved: "
                    f"{error}"
                )
        except EvaluationAgentError as error:
            st.error(str(error))

    evaluation = st.session_state["active_evaluation"]
    if evaluation is None:
        return

    st.caption(f"Compared with: {evaluation['source']}")
    st.markdown(f"**Question:** {evaluation['question']}")
    st.metric(
        "Practice score (not official marks)",
        f"{evaluation['score']} / {evaluation['maximum_score']}",
    )

    with st.container(border=True):
        st.subheader("Scoring rubric", icon=":material/rule:")
        for criterion in evaluation["criteria"]:
            st.markdown(
                f"**{criterion['name']} — {criterion['awarded_points']} / "
                f"{criterion['max_points']}**"
            )
            st.write(criterion["feedback"])

    correct_column, review_column = st.columns(2)
    with correct_column:
        st.subheader("Correct concepts", icon=":material/check_circle:")
        if evaluation["correct_concepts"]:
            st.markdown(
                "\n".join(f"- {point}" for point in evaluation["correct_concepts"])
            )
        else:
            st.info("No supported correct concepts were identified.")
    with review_column:
        st.subheader("Missing points", icon=":material/lightbulb:")
        if evaluation["missing_points"]:
            st.markdown(
                "\n".join(f"- {point}" for point in evaluation["missing_points"])
            )
        else:
            st.info("No important missing points were identified.")

    if evaluation["incorrect_explanations"]:
        st.subheader("Explanations to review", icon=":material/warning:")
        st.markdown(
            "\n".join(
                f"- {point}" for point in evaluation["incorrect_explanations"]
            )
        )
    else:
        st.success("No incorrect explanations were identified from the uploaded notes.")

    st.subheader("Overall feedback", icon=":material/forum:")
    st.write(evaluation["overall_feedback"])
    st.subheader("Ways to improve", icon=":material/trending_up:")
    st.markdown("\n".join(f"- {tip}" for tip in evaluation["improvements"]))


def _save_study_task_progress(
    plan_id: str,
    task_id: str,
    checkbox_key: str,
) -> None:
    """Persist a task checkbox change before Streamlit reruns the page."""
    from utils.study_plan_store import StudyPlanStoreError, set_study_task_completed

    try:
        set_study_task_completed(
            plan_id=plan_id,
            task_id=task_id,
            completed=bool(st.session_state[checkbox_key]),
        )
    except StudyPlanStoreError as error:
        st.session_state["planner_progress_error"] = str(error)
    else:
        st.session_state["planner_progress_error"] = None


def render_study_planner() -> None:
    """Collect study goals, create a timetable, and track saved task progress."""
    from agents.study_planner_agent import (
        StudyPlannerError,
        generate_study_plan,
    )
    from utils.study_plan_store import (
        StudyPlanStoreError,
        get_study_plan,
        list_study_plans,
        save_study_plan,
    )
    from utils.study_planner import (
        StudyPlanInputError,
        parse_study_plan_inputs,
    )

    st.title("Study planner", icon=":material/calendar_month:")
    st.write("Create a realistic daily timetable around your subjects and exams.")
    st.caption(
        "Enter topics as Subject | Difficulty or Subject | Topic | Difficulty, "
        "and exam dates as Subject | YYYY-MM-DD. The Subjects field is optional "
        "when subjects are listed in Topics and difficulty. Your study inputs "
        "are sent to the configured cloud provider when you create a plan."
    )

    progress_error = st.session_state.get("planner_progress_error")
    if progress_error:
        st.error(progress_error)
        st.session_state["planner_progress_error"] = None

    try:
        saved_plans = list_study_plans(st.session_state["student_id"])
    except StudyPlanStoreError as error:
        st.error(str(error))
        saved_plans = []

    with st.form("study_plan_form"):
        subjects_text = st.text_input(
            "Subjects (optional if listed below)",
            placeholder="Computer Networks, Computer Architecture",
            key="planner_subjects",
        )
        topics_text = st.text_area(
            "Topics and difficulty",
            placeholder=(
                "Computer Networks | Hard\n"
                "Computer Architecture | Easy"
            ),
            key="planner_topics",
        )
        exam_dates_text = st.text_area(
            "Exam dates",
            placeholder=(
                "Computer Networks | 2027-01-03\n"
                "Computer Architecture | 2027-01-10"
            ),
            key="planner_exam_dates",
        )
        available_hours = st.number_input(
            "Available study hours per day",
            min_value=0.5,
            max_value=12.0,
            value=2.0,
            step=0.5,
            key="planner_hours_per_day",
        )
        create_clicked = st.form_submit_button(
            "Create study plan",
            key="create_study_plan",
            icon=":material/event_note:",
            type="primary",
        )

    if create_clicked:
        try:
            study_topics = parse_study_plan_inputs(
                subjects_text=subjects_text,
                topics_text=topics_text,
                exam_dates_text=exam_dates_text,
            )
            plan_start_date = date.today()
            with st.spinner("Building your study timetable..."):
                generated_plan = generate_study_plan(
                    study_topics=study_topics,
                    available_hours_per_day=available_hours,
                    start_date=plan_start_date,
                )
            plan_end_date = max(
                date.fromisoformat(topic["exam_date"]) for topic in study_topics
            )
            plan_id = save_study_plan(
                title=generated_plan["title"],
                start_date=plan_start_date.isoformat(),
                end_date=plan_end_date.isoformat(),
                available_hours_per_day=available_hours,
                study_topics=study_topics,
                tasks=generated_plan["tasks"],
                student_id=st.session_state["student_id"],
            )
            st.session_state["selected_study_plan_id"] = plan_id
            st.success("Your study plan was saved.")
            try:
                saved_plans = list_study_plans(st.session_state["student_id"])
            except StudyPlanStoreError as error:
                st.error(str(error))
        except StudyPlanInputError as error:
            st.error(str(error))
        except StudyPlannerError as error:
            st.error(str(error))
        except StudyPlanStoreError as error:
            st.error(str(error))

    if not saved_plans:
        st.info("Your saved study plans will appear here after you create one.")
        return

    plans_by_id = {plan["id"]: plan for plan in saved_plans}
    if st.session_state["selected_study_plan_id"] not in plans_by_id:
        st.session_state["selected_study_plan_id"] = saved_plans[0]["id"]
    selected_plan_id = st.selectbox(
        "Saved study plans",
        options=list(plans_by_id),
        format_func=lambda plan_id: (
            f"{plans_by_id[plan_id]['title']} "
            f"({plans_by_id[plan_id]['start_date']} to "
            f"{plans_by_id[plan_id]['end_date']})"
        ),
        key="selected_study_plan_id",
    )

    try:
        plan = get_study_plan(
            selected_plan_id,
            student_id=st.session_state["student_id"],
        )
    except StudyPlanStoreError as error:
        st.error(str(error))
        return
    if plan is None:
        st.error("The selected saved study plan could not be found.")
        return

    tasks = plan["tasks"]
    completed_count = sum(bool(task["completed"]) for task in tasks)
    st.progress(
        completed_count / len(tasks),
        text=f"{completed_count} of {len(tasks)} tasks completed",
    )

    minutes_by_subject: dict[str, int] = {}
    priority_by_topic: dict[tuple[str, str], dict] = {}
    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    revision_tasks = []
    daily_tasks: dict[str, list[dict]] = {}
    for task in tasks:
        daily_tasks.setdefault(task["task_date"], []).append(task)
        if task["task_type"] == "break":
            continue
        minutes_by_subject[task["subject"]] = (
            minutes_by_subject.get(task["subject"], 0) + task["duration_minutes"]
        )
        if task["task_type"] == "revision":
            revision_tasks.append(task)
        topic_key = (task["subject"], task["topic"])
        previous_priority = priority_by_topic.get(topic_key)
        if (
            previous_priority is None
            or priority_rank[task["priority"]]
            < priority_rank[previous_priority["priority"]]
        ):
            priority_by_topic[topic_key] = task

    st.subheader("Subject-wise time allocation", icon=":material/pie_chart:")
    for subject, minutes in sorted(minutes_by_subject.items()):
        st.write(f"- **{subject}:** {minutes / 60:.1f} study hours")

    st.subheader("Priority topics", icon=":material/priority_high:")
    prioritized_topics = sorted(
        priority_by_topic.values(),
        key=lambda task: (
            priority_rank[task["priority"]],
            task["task_date"],
            task["subject"],
        ),
    )[:10]
    if prioritized_topics:
        for task in prioritized_topics:
            st.write(
                f"- **{task['priority']} - {task['subject']}: {task['topic']}** "
                f"({task['reason']})"
            )
    else:
        st.info("No priority topics were included in this saved plan.")

    st.subheader("Revision schedule", icon=":material/replay:")
    if revision_tasks:
        for task in revision_tasks:
            st.write(
                f"- **{task['task_date']} - {task['subject']}: {task['topic']}** "
                f"({task['duration_minutes']} min): {task['activity']}"
            )
    else:
        st.info("No revision sessions were included in this saved plan.")

    st.subheader("Daily timetable and progress", icon=":material/calendar_month:")
    st.caption(
        "Tasks are ordered within each day. Break reminders are separate tasks "
        "and do not count toward your available study hours."
    )
    for task_date, daily_items in sorted(daily_tasks.items()):
        with st.expander(task_date, expanded=task_date == date.today().isoformat()):
            for task in daily_items:
                checkbox_key = f"planner_task_{plan['id']}_{task['id']}"
                st.session_state.setdefault(
                    checkbox_key,
                    bool(task["completed"]),
                )
                if task["task_type"] == "break":
                    label = (
                        f"Session {task['session_order']}: Break reminder - "
                        f"{task['duration_minutes']} min"
                    )
                else:
                    label = (
                        f"Session {task['session_order']}: {task['subject']} - "
                        f"{task['topic']} - {task['activity']} "
                        f"({task['duration_minutes']} min)"
                    )
                st.checkbox(
                    label,
                    key=checkbox_key,
                    on_change=_save_study_task_progress,
                    args=(plan["id"], task["id"], checkbox_key),
                )
                st.caption(
                    f"{task['priority']} priority - {task['reason']}"
                )


def render_study_assistant() -> None:
    """Run a coordinated study workflow and show the collected agent results."""
    from agents.study_assistant_coordinator import (
        StudyAssistantCoordinatorError,
        coordinate_study_request,
    )
    from agents.evaluation_agent import ANSWER_TYPES
    from agents.quiz_agent import DIFFICULTIES, QUIZ_FORMATS

    st.title("Study Assistant Coordinator", icon=":material/hub:")
    st.write(
        "Describe your learning goal. The coordinator selects only the agents "
        "needed and passes useful results between them."
    )
    st.caption(
        "It makes one routing call, runs each selected specialist once, and "
        "assembles the final response without an extra synthesis call."
    )
    with st.expander("How the agents collaborate"):
        st.code(
            "Student request + selected PDF notes\n"
            "                |\n"
            "                v\n"
            "     Study Assistant Coordinator\n"
            "                |\n"
            "   selects only the needed agents\n"
            "                |\n"
            "  Explanation -> Quiz -> Evaluation -> Study Planner\n"
            "       explanation guides quiz; evaluation gaps guide revision\n"
            "                |\n"
            "                v\n"
            "       One response with collected results",
            language="text",
        )
        st.write(
            "The arrows show the order for a complete learning cycle. A shorter "
            "request runs only its relevant agents; the coordinator never calls "
            "the other agents just to fill the workflow."
        )

    uploaded_documents = [
        document
        for document in st.session_state["uploaded_documents"]
        if document.get("text")
    ]
    documents_by_path = {
        document["stored_path"]: document for document in uploaded_documents
    }
    if not uploaded_documents:
        st.info(
            "Upload notes to use Explanation, Quiz, or Evaluation. The Study "
            "Planner can still create a timetable without a PDF."
        )

    with st.form("study_assistant_coordinator_form"):
        student_request = st.text_area(
            "What would you like help with?",
            placeholder=(
                "Run a complete study cycle: explain photosynthesis, quiz me, "
                "evaluate my answer, and schedule revision for my weak areas."
            ),
            key="coordinator_request",
        )
        selected_path = None
        if documents_by_path:
            selected_path = st.selectbox(
                "Study material for the learning agents",
                options=list(documents_by_path),
                format_func=lambda path: (
                    f"{documents_by_path[path]['subject']} — "
                    f"{documents_by_path[path]['file_name']}"
                ),
                key="coordinator_source_path",
            )

        st.subheader("Quiz options")
        quiz_format = st.selectbox(
            "Question format",
            options=QUIZ_FORMATS,
            key="coordinator_quiz_format",
        )
        difficulty = st.selectbox(
            "Difficulty",
            options=DIFFICULTIES,
            index=1,
            key="coordinator_quiz_difficulty",
        )
        question_count = st.number_input(
            "Number of quiz questions",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="coordinator_question_count",
        )

        st.subheader("Answer to evaluate (optional)")
        evaluation_question = st.text_input(
            "Question you answered",
            key="coordinator_evaluation_question",
        )
        student_answer = st.text_area(
            "Your written answer",
            key="coordinator_student_answer",
        )
        answer_type = st.selectbox(
            "Answer type",
            options=ANSWER_TYPES,
            index=1,
            key="coordinator_answer_type",
        )

        st.subheader("Study plan details (optional)")
        subjects_text = st.text_input(
            "Subjects (optional if listed below)",
            placeholder="Computer Networks, Computer Architecture",
            key="coordinator_subjects",
        )
        topics_text = st.text_area(
            "Topics and difficulty",
            placeholder=(
                "Computer Networks | Hard\n"
                "Computer Architecture | Easy"
            ),
            key="coordinator_topics",
        )
        exam_dates_text = st.text_area(
            "Exam dates",
            placeholder=(
                "Computer Networks | 2027-01-03\n"
                "Computer Architecture | 2027-01-10"
            ),
            key="coordinator_exam_dates",
        )
        available_hours = st.number_input(
            "Available study hours per day",
            min_value=0.5,
            max_value=12.0,
            value=2.0,
            step=0.5,
            key="coordinator_hours_per_day",
        )
        submitted = st.form_submit_button(
            "Coordinate study session",
            icon=":material/auto_awesome:",
            type="primary",
            key="run_study_coordinator",
        )

    if submitted:
        st.session_state["coordinated_result"] = None
        st.session_state["active_quiz"] = None
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_answers"] = []
        st.session_state["quiz_score"] = None
        selected_document = (
            documents_by_path.get(selected_path) if selected_path else None
        )
        try:
            with st.status(
                "Coordinator is selecting the right agents...",
                expanded=True,
            ) as status:
                status.write(
                    "Checking which agents match your request and which inputs "
                    "are available."
                )
                result = coordinate_study_request(
                    student_request=student_request,
                    study_material=(
                        selected_document["text"] if selected_document else ""
                    ),
                    quiz_format=quiz_format,
                    difficulty=difficulty,
                    question_count=int(question_count),
                    evaluation_question=evaluation_question,
                    student_answer=student_answer,
                    answer_type=answer_type,
                    subjects_text=subjects_text,
                    topics_text=topics_text,
                    exam_dates_text=exam_dates_text,
                    available_hours_per_day=available_hours,
                    progress_callback=lambda step: status.write(step),
                    student_id=st.session_state["student_id"],
                    note_id=(
                        selected_document.get("note_id")
                        if selected_document
                        else None
                    ),
                    source_file_name=(
                        selected_document["file_name"]
                        if selected_document
                        else "Study notes"
                    ),
                )
                status.update(
                    label="Study session completed",
                    state="complete",
                    expanded=False,
                )
            st.session_state["coordinated_result"] = result
            if result["quiz"] is not None:
                source_name = (
                    selected_document["file_name"]
                    if selected_document
                    else "Uploaded study notes"
                )
                st.session_state["active_quiz"] = {
                    "id": uuid.uuid4().hex,
                    "source": source_name,
                    "note_id": (
                        selected_document.get("note_id")
                        if selected_document
                        else None
                    ),
                    "question_type": quiz_format,
                    "difficulty": difficulty,
                    "questions": result["quiz"],
                }
        except StudyAssistantCoordinatorError as error:
            st.error(str(error))

    coordinated_result = st.session_state.get("coordinated_result")
    if coordinated_result is not None:
        st.markdown(coordinated_result["final_response"])
        if coordinated_result["quiz"] is not None:
            active_quiz = st.session_state["active_quiz"]
            if active_quiz is not None:
                st.caption(f"Questions based on: {active_quiz['source']}")
                _render_active_quiz(active_quiz)
        if coordinated_result["study_plan"] is not None:
            plan = coordinated_result["study_plan"]
            st.subheader("Timetable preview", icon=":material/calendar_month:")
            preview_rows = [
                {
                    "Date": task["task_date"],
                    "Subject": task["subject"],
                    "Topic": task["topic"],
                    "Activity": task["activity"],
                    "Minutes": task["duration_minutes"],
                    "Priority": task["priority"],
                }
                for task in plan["tasks"][:10]
            ]
            st.dataframe(
                preview_rows,
                hide_index=True,
                key=f"coordinator_plan_preview_{coordinated_result['study_plan_id']}",
            )
            st.caption(
                "The full timetable and completion checkboxes are available in "
                "Study Planner."
            )
            st.button(
                "Open Study Planner",
                icon=":material/open_in_new:",
                on_click=select_page,
                args=("Study Planner",),
                key="coordinator_open_planner",
            )


def render_student_profile() -> None:
    """Edit the local student profile and review saved activity history."""
    from utils.study_plan_store import StudyPlanStoreError, list_study_plans

    st.title("Student profile", icon=":material/account_circle:")
    st.caption(
        "This is a local profile for this application on this computer. It does "
        "not create an account or synchronize data to a server."
    )
    student_id = st.session_state["student_id"]
    try:
        profile = get_student_profile(student_id)
    except StudyDataStoreError as error:
        st.error(str(error))
        return
    if profile is None:
        st.error("The local student profile was not found. Restart the app to retry setup.")
        return

    st.session_state.setdefault("profile_display_name", profile["display_name"])
    st.session_state.setdefault("profile_study_level", profile["study_level"])
    st.session_state.setdefault("profile_institution", profile["institution"])
    with st.form("student_profile_form"):
        display_name = st.text_input(
            "Display name",
            key="profile_display_name",
        )
        study_level = st.text_input(
            "Study level",
            placeholder="For example: first-year university",
            key="profile_study_level",
        )
        institution = st.text_input(
            "School or institution (optional)",
            key="profile_institution",
        )
        save_profile = st.form_submit_button(
            "Save profile",
            icon=":material/save:",
            type="primary",
            key="save_student_profile",
        )

    if save_profile:
        try:
            save_student_profile(
                display_name=display_name,
                study_level=study_level,
                institution=institution,
                student_id=student_id,
            )
            st.success("Student profile saved in the local SQLite database.")
        except StudyDataStoreError as error:
            st.error(str(error))

    st.subheader("Uploaded notes")
    try:
        notes = list_uploaded_notes(student_id)
        if notes:
            st.dataframe(
                [
                    {
                        "File": note["file_name"],
                        "Subject": note["subject"],
                        "Pages": note["page_count"],
                        "Uploaded": note["uploaded_at"],
                    }
                    for note in notes
                ],
                hide_index=True,
                key="profile_uploaded_notes",
            )
        else:
            st.info("No uploaded notes have been saved yet.")
    except StudyDataStoreError as error:
        st.error(str(error))

    st.subheader("Quiz results")
    try:
        quiz_history = list_quiz_history(student_id)
        if quiz_history:
            st.dataframe(
                [
                    {
                        "Submitted": item["submitted_at"],
                        "Format": item["question_type"],
                        "Difficulty": item["difficulty"],
                        "Result": (
                            f"{item['score']} / {item['total_questions']}"
                            if item["score"] is not None
                            else "Submitted; written questions are not auto-scored"
                        ),
                        "Source": item["source_file_name"],
                    }
                    for item in quiz_history
                ],
                hide_index=True,
                key="profile_quiz_history",
            )
        else:
            st.info("Quiz results will appear here after you submit a quiz.")
    except StudyDataStoreError as error:
        st.error(str(error))

    st.subheader("Evaluation history")
    try:
        evaluation_history = list_evaluation_history(student_id)
        if evaluation_history:
            st.dataframe(
                [
                    {
                        "Evaluated": item["evaluated_at"],
                        "Question": item["question"],
                        "Answer type": item["answer_type"],
                        "Practice score": (
                            f"{item['score']} / {item['maximum_score']}"
                        ),
                        "Source": item["source_file_name"],
                    }
                    for item in evaluation_history
                ],
                hide_index=True,
                key="profile_evaluation_history",
            )
            for item in evaluation_history[:5]:
                with st.expander(
                    f"{item['question']} — {item['score']} / "
                    f"{item['maximum_score']}"
                ):
                    st.markdown("**Your answer**")
                    st.write(item["student_answer"])
                    st.markdown("**Feedback**")
                    st.write(item["feedback"]["overall_feedback"])
                    st.markdown("**Suggested improvements**")
                    for tip in item["feedback"]["improvements"]:
                        st.write(f"- {tip}")
        else:
            st.info("Evaluation history will appear here after an answer is evaluated.")
    except StudyDataStoreError as error:
        st.error(str(error))

    st.subheader("Study plans")
    try:
        saved_plans = list_study_plans(student_id)
        if saved_plans:
            st.dataframe(
                [
                    {
                        "Plan": plan["title"],
                        "Start": plan["start_date"],
                        "End": plan["end_date"],
                        "Tasks": plan["task_count"],
                        "Completed": plan["completed_count"],
                    }
                    for plan in saved_plans
                ],
                hide_index=True,
                key="profile_study_plans",
            )
        else:
            st.info("Saved study plans will appear here after you create one.")
    except StudyPlanStoreError as error:
        st.error(str(error))


render_sidebar()

# Render only the selected section so the sidebar behaves like app navigation.
active_page = st.session_state["active_page"]
if active_page == "Dashboard":
    render_dashboard()
elif active_page == "Study Assistant":
    render_study_assistant()
elif active_page == "Student Profile":
    render_student_profile()
elif active_page == "Upload Notes":
    render_upload_notes()
elif active_page == "AI Tutor":
    render_ai_tutor()
elif active_page == "Quiz Generator":
    render_quiz_generator()
elif active_page == "Answer Evaluation":
    render_answer_evaluation()
elif active_page == "Study Planner":
    render_study_planner()
