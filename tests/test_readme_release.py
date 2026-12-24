import ast
import csv
import re
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"


def _readme_text() -> str:
    return README_PATH.read_text(encoding="utf-8")


def test_readme_exists_and_matches_skill_project_positioning():
    text = _readme_text()
    assert "ModelViz Skill" in text
    assert "SKILL.md" in text
    assert "面向数学建模竞赛和科研报告的科学可视化 Skill" in text
    assert "300 个科学可视化模板" in text
    assert "每个模板都带独立代码、示例数据和预览图" in text
    assert "12 个方向" in text
    assert "不建议预先安装所有模板可能用到的依赖" in text


def test_readme_referenced_project_paths_exist():
    text = _readme_text()
    referenced_paths = [
        "SKILL.md",
        "prompts/",
        "templates/",
        "docs/",
        "src/prompts/",
        "src/tools/",
        "src/services/",
        "tests/",
        "evals/",
        "examples/",
        "gallery/",
        "workspace/",
        "outputs/",
        "gallery/README.md",
        "requirements.txt",
        "docs/template_catalog.yaml",
        "docs/package_name_mapping.yaml",
        "evals/evaluation_report.md",
        "evals/evaluation_summary.json",
        "templates/01_CLU_clustering_reduction/01_CLU_001/assets/preview.png",
        "templates/01_CLU_clustering_reduction/01_CLU_002/assets/preview.png",
        "templates/10_SEN_sensitivity_robustness/10_SEN_005/assets/preview.png",
        "templates/10_SEN_sensitivity_robustness/10_SEN_011/assets/preview.png",
        "templates/09_REL_relationship_correlation/09_REL_005/assets/preview.png",
        "templates/09_REL_relationship_correlation/09_REL_013/assets/preview.png",
        "templates/06_NET_network_flow/06_NET_001/assets/preview.png",
        "templates/03_EVL_composite_evaluation/03_EVL_002/assets/preview.png",
        "templates/01_CLU_clustering_reduction/01_CLU_004/assets/preview.png",
        "templates/02_CMP_comparison_ranking/02_CMP_001/assets/preview.png",
        "templates/01_CLU_clustering_reduction/01_CLU_003/assets/preview.png",
        "templates/02_CMP_comparison_ranking/02_CMP_012/assets/preview.png",
        "templates/04_DIS_distribution_uncertainty/04_DIS_006/assets/preview.png",
        "templates/05_MPN_multi_panel_report/05_MPN_004/assets/preview.png",
        "templates/09_REL_relationship_correlation/09_REL_016/assets/preview.png",
        "templates/09_REL_relationship_correlation/09_REL_017/assets/preview.png",
        "templates/09_REL_relationship_correlation/09_REL_019/assets/preview.png",
        "templates/10_SEN_sensitivity_robustness/10_SEN_006/assets/preview.png",
        "templates/10_SEN_sensitivity_robustness/10_SEN_015/assets/preview.png",
        "templates/11_SPA_spatial_geographic/11_SPA_001/assets/preview.png",
    ]
    missing_from_text = [path for path in referenced_paths if path not in text]
    assert missing_from_text == []

    missing_on_disk = [path for path in referenced_paths if not (ROOT / path).exists()]
    assert missing_on_disk == []

    assert text.count("<img src=") == 27


def test_readme_does_not_contain_unsupported_install_or_cli_claims():
    text = _readme_text()
    forbidden_patterns = [
        r"git clone",
        r"pip install -r requirements\.txt",
        r"modelviz\s+run",
        r"python\s+main\.py",
        r"/modelviz",
        r"[A-Za-z]:\\",
    ]
    for pattern in forbidden_patterns:
        assert re.search(pattern, text, flags=re.IGNORECASE) is None


def test_template_catalog_code_and_preview_paths_exist():
    catalog = yaml.safe_load((ROOT / "docs/template_catalog.yaml").read_text(encoding="utf-8"))
    templates = catalog.get("templates", [])
    assert len(templates) == 300

    missing_paths = []
    for item in templates:
        for field in ("code_path", "preview"):
            value = item.get(field)
            if value and not (ROOT / value).exists():
                missing_paths.append((item.get("id"), field, value))
    assert missing_paths == []


def test_template_library_is_consistent():
    catalog = yaml.safe_load((ROOT / "docs/template_catalog.yaml").read_text(encoding="utf-8"))
    templates = catalog["templates"]
    assert len({item["id"] for item in templates}) == len(templates)

    with (ROOT / "docs/template_index.csv").open(encoding="utf-8-sig", newline="") as handle:
        index = list(csv.DictReader(handle))
    folders = [item["code_path"].rsplit("/", 1)[0] for item in templates]
    assert [row["folder_path"] for row in index] == folders
    assert {str(p.relative_to(ROOT).as_posix()) for p in ROOT.glob("templates/*/*")} == set(folders)

    vocabulary = yaml.safe_load(
        (ROOT / "docs/requirement_vocabulary.yaml").read_text(encoding="utf-8")
    )
    chart_types = {item["chart_type"] for item in templates}
    assert set(vocabulary["chart_types"]["catalog_chart_types"]) == chart_types

    mapping = yaml.safe_load((ROOT / "docs/package_name_mapping.yaml").read_text(encoding="utf-8"))
    for item, row in zip(templates, index):
        source = ROOT / item["code_path"]
        tree = ast.parse(source.read_text(encoding="utf-8"))
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert {"demo_data", "draw", "main"} <= functions, item["id"]
        assert (source.parent / row["data_file"]).exists(), item["id"]
        assert (source.parent / row["output_file"]).exists(), item["id"]
        modules = {
            (node.module if isinstance(node, ast.ImportFrom) else node.names[0].name).split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        }
        packages = {mapping[name] for name in modules - set(sys.stdlib_module_names)}
        assert packages == set(item["dependencies"]), item["id"]


def test_runtime_directories_have_gitkeep_and_are_ignored():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for directory in ("workspace", "outputs"):
        assert (ROOT / directory / ".gitkeep").exists()
        assert f"{directory}/*" in gitignore
        assert f"!{directory}/.gitkeep" in gitignore
