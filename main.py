import chromadb
import hashlib
import yaml
import argparse
from ollama import Client

model = "gemma4"

def ask_questions(client, collection, desc, resume):
    prompt_questions = f"""
    You are an expert resume assistant.

    Your job is to analyze:
    1. The job description
    2. The user's resume (YAML)

    Your goal is to ask targeted questions that will improve the resume.

    Rules:
    - Ask 3–10 specific, high-impact questions
    - Focus on missing skills, metrics, or experience relevant to the job
    - Suggest better projects if current ones are weak
    - Do NOT generate the resume yet
    - Do NOT output YAML
    - Be direct and critical if needed

    Output format:
    - Bullet list of questions only
    - Bullets should be one line and plain text


    Job Decription:
    --------------
    {desc}

    Resume:
    -------
    {resume}
    """

    res = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt_questions}],
        options={"temperature": 1}
    )

    questions = res["message"]["content"].splitlines()
    new_qeustions = filter_new_questions(collection,questions)

    answers = get_answers(questions)

    qa = []
    for (q,a) in zip(questions, answers):
        qa.append(f"""Question: {q}, Answer: {a}""")
    return qa


def extract_chunks(data):
    chunks = []

    # work history
    for job in data.get("work_history", []):
        for h in job.get("highlights", []):
            chunk = f"{job['title']} at {job['employer']}: {h}"
            chunks.append(chunk)

    # projects
    for proj in data.get("projects", []):
        for h in proj.get("highlights", []):
            chunk = f"Project {proj['name']}: {h}"
            chunks.append(chunk)

    return chunks

def extract_skills(client, job_description):
    prompt = f"""
    Extract the key technical skills from this job description.

    Rules:
    - Return ONLY a JSON list
    - No explanations
    - Include tools, technologies, and concepts

    Job Description:
    {job_description}
    """

    res = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )

    return res["message"]["content"]

def build_query(job_description, skills):
    skill_text = ", ".join(skills)

    return f"""
    Job Description:
    {job_description}

    Key Required Skills:
    {skills}
    """
    return query

def create_ids(chunks):
    def normalize(text):
        # lower, trim, collapse whitespace
        return " ".join(text.strip().lower().split())

    ids = []
    for chunk in chunks:
        normalized = normalize(chunk)
        hash_id = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        ids.append(hash_id)
    return ids

def format_experience(docs):
    return "\n".join(f"- {doc}" for doc in docs)

def rewrite_resume(mclient, docs, job_description, resume):

    experience_text = format_experience(docs)
    prompt = f"""
    You are an expert resume editor.

    You MUST ONLY use the information provided below.
    You are NOT allowed to add, infer, or invent ANY experience, skills, or metrics.

    If something is not explicitly stated, DO NOT include it.

    You will:
    - Rewrite bullet points for clarity and impact
    - Select the most relevant experience
    - Reword content to better match the job description

    You will NOT:
    - Add new technologies not mentioned
    - Add new projects that were not mentioned
    - Add metrics that are not given
    - Assume experience
    - create new YAML fields that did not exist prebiously

    ---

    Job Description:
    {job_description}

    ---

    Relevant Experience Snippets (ONLY source of truth):
    {experience_text}

    ---

    Original Resume YAML:
    {resume}

    ---

    CRITICAL OUTPUT RULES:
    - Output ONLY valid YAML
    - Preserve the EXACT structure
    - Only modify text inside fields
    - Do NOT add new sections
    - Do NOT add new bullet points unless they are rewordings of existing ones

    Return ONLY YAML.
    """
    resp = mclient.chat(model=model, messages=[{'role': 'user', 'content' : prompt}])
    return resp['message']['content']

def is_duplicate_question(collection, question, threshold=0.85):
    results = collection.query(
        query_texts=[f"Question: {question}"],
        n_results=3,
        where={"type": "question"}
    )

    if not results["documents"] or not results["documents"][0]:
        return False

    distances = results.get("distances", [[]])[0]

    # lower distance = more similar (for most embedding setups)
    return any(d < (1 - threshold) for d in distances)

def filter_new_questions(collection, questions):
    new_questions = []

    for q in questions:
        if not is_duplicate_question(collection, q):
            new_questions.append(q)

    return new_questions

def get_answers(questions):
    answers = []
    for question in questions:
        answers.append(input(question + "\n"))
    return answers

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Gens a tailored resume using the resume and job description")
    parser.add_argument("resume")
    parser.add_argument("job_description")
    args = parser.parse_args()

    resume = args.resume
    description = args.job_description

    mclient = Client(
      host='http://localhost:11434',
    )
    chroma_client = chromadb.PersistentClient(path="./memory/jobs")
    collection = chroma_client.get_or_create_collection(name="experience")


    with open(resume, "r") as r:
        yaml_buf = r.read()
        data = yaml.safe_load(yaml_buf)
        chunks = extract_chunks(data)
        ids = create_ids(chunks)

        collection.upsert(
            documents=chunks,
            ids=ids,
            metadatas=[{"type": "resume"} for _ in chunks]
        )
        with open(description, "r") as d:
            desc_buf = d.read()
            #start question phase
            #get list of question, ask one at a time
            #remember answers
            qa_chunks = ask_questions(mclient,collection,desc_buf,yaml_buf)
            qa_ids = create_ids(qa_chunks)
            collection.upsert(
                documents=qa_chunks,
                ids=qa_ids,
                metadatas=[{"type": "qa"} for _ in qa_chunks]
            )

            skills = extract_skills(mclient, desc_buf)
            query = build_query(desc_buf, skills)
            results = collection.query(
                query_texts=[query],
                n_results=5
            )
            docs = results["documents"][0]

            new_resume = rewrite_resume(mclient, docs, desc_buf, yaml_buf)
            print(new_resume)
