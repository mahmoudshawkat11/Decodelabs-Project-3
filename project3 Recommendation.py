
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

JOB_ROLES = {
    "Data Scientist": [
        "python", "machine learning", "statistics", "data analysis",
        "sql", "tensorflow", "deep learning", "numpy", "pandas", "visualization"
    ],
    "Machine Learning Engineer": [
        "python", "machine learning", "tensorflow", "pytorch", "deep learning",
        "model deployment", "mlops", "docker", "api", "numpy"
    ],
    "Data Analyst": [
        "sql", "data analysis", "excel", "visualization", "python",
        "statistics", "reporting", "tableau", "power bi", "pandas"
    ],
    "Backend Developer": [
        "python", "java", "sql", "api", "docker", "databases",
        "rest", "git", "linux", "nodejs"
    ],
    "Frontend Developer": [
        "javascript", "html", "css", "react", "nodejs",
        "typescript", "ui design", "api", "git", "responsive design"
    ],
    "Full Stack Developer": [
        "javascript", "python", "react", "nodejs", "sql",
        "api", "docker", "git", "html", "css"
    ],
    "DevOps Engineer": [
        "docker", "kubernetes", "aws", "linux", "ci cd",
        "automation", "git", "terraform", "cloud", "monitoring"
    ],
    "Cloud Engineer": [
        "aws", "azure", "cloud", "kubernetes", "docker",
        "terraform", "linux", "networking", "security", "automation"
    ],
    "Cybersecurity Analyst": [
        "networking", "security", "linux", "penetration testing",
        "firewalls", "encryption", "risk assessment", "python", "monitoring", "compliance"
    ],
    "AI Engineer": [
        "python", "machine learning", "deep learning", "tensorflow",
        "pytorch", "nlp", "computer vision", "api", "docker", "research"
    ],
    "Database Administrator": [
        "sql", "databases", "oracle", "mysql", "postgresql",
        "backup", "performance tuning", "linux", "security", "data modeling"
    ],
    "Mobile Developer": [
        "swift", "kotlin", "java", "react", "flutter",
        "api", "mobile design", "git", "firebase", "testing"
    ],
    "Systems Administrator": [
        "linux", "windows", "networking", "automation", "security",
        "monitoring", "scripting", "cloud", "backup", "virtualization"
    ],
    "NLP Engineer": [
        "python", "nlp", "machine learning", "deep learning", "transformers",
        "pytorch", "tensorflow", "linguistics", "text processing", "research"
    ],
    "Computer Vision Engineer": [
        "python", "computer vision", "deep learning", "opencv",
        "tensorflow", "pytorch", "image processing", "machine learning", "research", "numpy"
    ],
}


def get_user_skills():
    
    print("=" * 60)
    print("    Tech Stack Recommender  |  DecodeLabs Batch 2026")
    print("=" * 60)
    print("\nThis engine maps your skills to the best-matching")
    print("tech career paths using TF-IDF + Cosine Similarity.\n")
    print("-" * 60)
    print("Enter your skills one at a time.")
    print("Type 'done' when finished (minimum 3 skills required).")
    print("-" * 60)

    skills = []
    while True:
        skill = input(f"  Skill {len(skills) + 1}: ").strip().lower()

        if skill == "done":
            if len(skills) < 3:
                print(f"  [!] You need at least 3 skills. Currently: {len(skills)}. Add more.\n")
                continue
            break
        elif skill == "":
            print("  [!] Skill cannot be empty. Please try again.")
            continue
        elif skill in skills:
            print(f"  [!] '{skill}' already added. Try a different skill.")
            continue
        else:
            skills.append(skill)
            print(f"  [+] Added: '{skill}'  (Total: {len(skills)})")

    print(f"\n  Your skill profile: {skills}\n")
    return skills

def build_corpus(user_skills):
    corpus = []
    role_names = []

    for role, skills in JOB_ROLES.items():
        corpus.append(" ".join(skills))   
        role_names.append(role)

    user_document = " ".join(user_skills)
    corpus.append(user_document)

    return corpus, role_names

def compute_similarity(user_skills):
   
    corpus, role_names = build_corpus(user_skills)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    user_vector = tfidf_matrix[-1]

    role_vectors = tfidf_matrix[:-1]

    similarities = cosine_similarity(user_vector, role_vectors)[0]

    return similarities, role_names

def rank_and_filter(similarities, role_names, top_n=3):
    """
    Step 3 — SORTING: Sort by cosine similarity score (descending).
    Step 4 — FILTERING: Truncate to Top-N to prevent choice overload.
    """
    
    scored = list(zip(role_names, similarities))

    scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)

    return scored_sorted[:top_n]



def display_recommendations(top_roles, user_skills):
    print("=" * 60)
    print("         TOP CAREER PATH RECOMMENDATIONS")
    print("=" * 60)
    print(f"  Based on your skills: {', '.join(user_skills)}")
    print("-" * 60)

    medals = ["🥇", "🥈", "🥉"]

    for i, (role, score) in enumerate(top_roles):
        medal = medals[i] if i < 3 else f"#{i+1}"
        match_pct = score * 100
        role_skills = JOB_ROLES[role]
        overlapping = [s for s in user_skills if s in role_skills]

        print(f"\n  {medal}  {role}")
        print(f"      Match Score : {match_pct:.1f}%")
        print(f"      Key Skills  : {', '.join(role_skills[:5])}...")
        if overlapping:
            print(f"      Your Match  : {', '.join(overlapping)}")
        else:
            print(f"      Your Match  : No exact overlap — broaden your skills!")

    print("\n" + "=" * 60)
    print("  Tip: Add more specific skills to improve your matches.")
    print("=" * 60)


def run_recommender():

    user_skills = get_user_skills()

    print("  [~] Analysing your profile against 15 career paths...")
    print("  [~] Applying TF-IDF weighting...")
    print("  [~] Computing Cosine Similarity scores...\n")

    similarities, role_names = compute_similarity(user_skills)
    top_roles = rank_and_filter(similarities, role_names, top_n=3)

    display_recommendations(top_roles, user_skills)

    again = input("\n  Run another recommendation? (yes / no): ").strip().lower()
    if again in ("yes", "y"):
        print()
        run_recommender()
    else:
        print("\n  Goodbye! Keep building your skills. 🚀")
        print("=" * 60)

if __name__ == "__main__":
    run_recommender()
