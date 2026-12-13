import pytest

from scout.schemas import AnalysedPosting
from scout.skills import appears_in, count_skills, is_specific, skill_key


def analysed(id, *skills):
    return AnalysedPosting(posting_id=id, relevant=True, skills=list(skills))


@pytest.mark.parametrize(
    "variants",
    [
        ("Postgres", "PostgreSQL", "postgre sql"),
        ("Power BI", "PowerBI", "power-bi", "Microsoft Power BI"),
        ("React", "ReactJS", "React.js"),
        ("Python", "Python 3", "python3"),
        ("Excel", "MS Excel", "Microsoft Excel"),
        ("Civil 3D", "AutoCAD Civil 3D"),
    ],
)
def test_variants_share_a_key(variants):
    assert len({skill_key(v) for v in variants}) == 1


def test_similar_names_stay_apart():
    assert len({skill_key(v) for v in ("Java", "JavaScript", "C", "C++", "C#", "S3")}) == 6


def test_each_skill_counts_once_per_posting():
    result = count_skills(
        [analysed("1", "Postgres", "PostgreSQL", "SQL"), analysed("2", "postgresql")]
    )
    assert result == [("PostgreSQL", ["1", "2"]), ("SQL", ["1"])]


@pytest.mark.parametrize(
    ("skill", "text", "expected"),
    [
        ("Power BI", "Dashboards in PowerBI", True),
        ("React", "We use ReactJS", True),
        ("Java", "Strong JavaScript needed", False),
        ("C", "C++ developer", False),
        ("C++", "Modern C++ developer", True),
        ("R", "Python or R, and SQL", True),
        ("Tableau", "SQL and Excel", False),
        ("Expected Credit Loss (ECL)", "models for Expected Credit Loss (ECL) and", True),
    ],
)
def test_appears_in(skill, text, expected):
    assert appears_in(skill, text) is expected


@pytest.mark.parametrize(
    ("skill", "role", "expected"),
    [
        ("SolidWorks", "Mechanical Engineer", True),
        ("Design", "Mechanical Engineer", False),
        ("Data Analytics", "Data Analyst", False),
        ("Java", "Java Developer", False),
        ("Spring Boot", "Java Developer", True),
        ("detailed/fabrication drawings", "Mechanical Engineer", False),
        ("CI/CD", "Java Developer", True),
        ("  ", "Nurse", False),
    ],
)
def test_is_specific(skill, role, expected):
    assert is_specific(skill, role) is expected
