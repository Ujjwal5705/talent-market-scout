"""Merge spelling variants of skills and count each skill once per posting."""

import re
from collections import Counter, defaultdict

from scout.schemas import AnalysedPosting

# Only variants that cannot be matched by removing spaces and punctuation
ALIASES = {
    "autocadcivil3d": "civil3d",
    "postgres": "postgresql",
    "psql": "postgresql",
    "js": "javascript",
    "es6": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "nodejs": "node",
    "vuejs": "vue",
    "angularjs": "angular",
    "nextjs": "next",
    "golang": "go",
    "k8s": "kubernetes",
    "amazonwebservices": "aws",
    "googlecloud": "gcp",
    "googlecloudplatform": "gcp",
    "microsoftazure": "azure",
    "msexcel": "excel",
    "microsoftexcel": "excel",
    "advancedexcel": "excel",
    "microsoftpowerbi": "powerbi",
    "mspowerbi": "powerbi",
    "microsoftoffice": "msoffice",
    "officesuite": "msoffice",
    "microsoftofficesuite": "msoffice",
    "microsoftsqlserver": "sqlserver",
    "mssql": "sqlserver",
    "mssqlserver": "sqlserver",
    "mongo": "mongodb",
    "sklearn": "scikitlearn",
    "ml": "machinelearning",
    "ai": "artificialintelligence",
    "cicd": "cicdpipelines",
    "restapi": "restapis",
    "restfulapis": "restapis",
    "restfulapi": "restapis",
    "professionalengineer": "pelicense",
    "pe": "pelicense",
    "peregistration": "pelicense",
    "autocadd": "autocad",
}  # fmt: skip

# Names to show where the raw spelling would look odd
DISPLAY = {
    "postgresql": "PostgreSQL",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "react": "React",
    "node": "Node.js",
    "next": "Next.js",
    "go": "Go",
    "powerbi": "Power BI",
    "excel": "Excel",
    "msoffice": "Microsoft Office",
    "sqlserver": "SQL Server",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "gcp": "GCP",
    "machinelearning": "Machine Learning",
    "artificialintelligence": "AI",
    "cicdpipelines": "CI/CD",
    "restapis": "REST APIs",
    "pelicense": "PE License",
}


# Words that appear in nearly every ad and tell a client nothing
TOO_GENERAL = {
    "ai", "analysis", "analytics", "artificialintelligence", "automation", "bi",
    "businessintelligence", "cloud", "coding", "communication", "compliance", "customerservice",
    "dashboards", "data", "dataanalysis", "dataanalytics", "design", "development",
    "documentation", "engineering", "governance", "leadership", "maintenance", "management",
    "manufacturing", "operations", "planning", "programming", "quality", "reporting", "research",
    "safety", "software", "support", "teamwork", "testing", "training", "troubleshooting",
}  # fmt: skip

# Other common names, for searches where one spelling would miss many ads
OTHER_NAMES = {
    "postgresql": ["Postgres"],
    "gcp": ["Google Cloud"],
    "kubernetes": ["k8s"],
    "javascript": ["JS"],
    "node": ["NodeJS"],
    "react": ["ReactJS"],
    "pelicense": ["Professional Engineer", "PE"],
}


def skill_key(name: str) -> str:
    """One key for all spellings, so 'Power-BI', 'power bi' and 'PowerBI' are the same."""
    text = re.sub(r"\(.*?\)", " ", name.lower())
    key = re.sub(r"[^a-z0-9+#]", "", text)
    key = re.sub(r"(?<=[a-z]{3})\d+(\.\d+)?$", "", key)  # Python 3 becomes python
    return ALIASES.get(key, key)


def is_specific(name: str, role: str) -> bool:
    """False for broad words, lists such as "A/B drawings", and repeats of the job title."""
    words = re.findall(r"[a-z0-9+#]+", name.lower())
    return (
        bool(words)
        and skill_key(name) not in TOO_GENERAL
        and len(words) <= 3
        and not ("/" in name and " " in name)
        and not set(words) <= set(re.findall(r"[a-z0-9+#]+", role.lower()))
    )


def display_name(raw: str) -> str:
    return DISPLAY.get(skill_key(raw), raw.strip())


def search_names(skill: str) -> list[str]:
    """Every spelling worth searching for."""
    return [skill, *OTHER_NAMES.get(skill_key(skill), [])]


def appears_in(skill: str, text: str) -> bool:
    """True when the skill is really written in the text. Catches skills the LLM made up."""
    parts = re.findall(r"[a-z0-9+#]+", skill.lower())
    if not parts:
        return False
    pattern = r"[\s\-_./&()]*".join(map(re.escape, parts))
    return re.search(rf"(?<![a-z0-9]){pattern}(?:js|s)?(?![a-z0-9+#])", text.lower()) is not None


def count_skills(analysed: list[AnalysedPosting]) -> list[tuple[str, list[str]]]:
    """Return (skill name, ids of postings that ask for it), most requested first."""
    postings: dict[str, list[str]] = defaultdict(list)
    spellings: dict[str, Counter] = defaultdict(Counter)
    for item in analysed:
        by_key = {skill_key(raw): raw.strip() for raw in item.skills}
        for key, raw in by_key.items():
            if key:
                postings[key].append(item.posting_id)
                spellings[key][raw] += 1
    ranked = sorted(postings.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    return [(DISPLAY.get(key) or spellings[key].most_common(1)[0][0], ids) for key, ids in ranked]
