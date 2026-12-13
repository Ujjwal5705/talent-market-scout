"""Merge spelling variants of skills and count each skill once per posting."""

import re
from collections import Counter, defaultdict

from scout.schemas import AnalysedPosting

# Only variants that cannot be matched by removing spaces and punctuation
ALIASES = {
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
    "registerednurse": "rnlicense",
    "rn": "rnlicense",
    "professionalengineer": "pelicense",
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
    "rnlicense": "RN License",
    "pelicense": "PE License",
}


def skill_key(name: str) -> str:
    """One key for all spellings, so 'Power-BI', 'power bi' and 'PowerBI' are the same."""
    text = re.sub(r"\(.*?\)", " ", name.lower())
    key = re.sub(r"[^a-z0-9+#]", "", text)
    key = re.sub(r"(?<=[a-z]{3})\d+(\.\d+)?$", "", key)  # Python 3 becomes python
    return ALIASES.get(key, key)


def appears_in(skill: str, text: str) -> bool:
    """True when the skill is really written in the text. Catches skills the LLM made up."""
    parts = re.findall(r"[a-z0-9+#]+", skill.lower())
    if not parts:
        return False
    pattern = r"[\s\-_./&]*".join(map(re.escape, parts))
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
