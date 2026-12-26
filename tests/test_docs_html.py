from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from ruqola.gpuq.scheduler.fairshare import HALF_LIFE_H
from ruqola.gpuq.scheduler.model import MAX_RUNTIME_H
from ruqola.gpuq.scheduler.planner import FIFO_H
from ruqola.policy import ENV, GPUQ, QUOTA, SCRATCH, USERS

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
INDEX_HTML = DOCS_DIR / "index.html"
NOJEKYLL = DOCS_DIR / ".nojekyll"
DAY0_MD = DOCS_DIR / "day0-rebuild.md"
HANDOVER_MD = DOCS_DIR / "handover.md"
README_MD = REPO_ROOT / "README.md"

_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

_EXTERNAL_URL_RE = re.compile(r"(?:https?:)?//", re.IGNORECASE)
_CSS_EXTERNAL_RE = re.compile(
    r"@import\b|url\(\s*['\"]?(?:https?:)?//",
    re.IGNORECASE,
)


class _DocsHTMLInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.tag_errors: list[str] = []
        self.ids: list[str] = []
        self.fragment_links: list[str] = []
        self.script_srcs: list[str] = []
        self.link_tags: list[dict[str, str]] = []
        self.style_blocks: list[str] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.tablists: list[dict[str, str]] = []
        self.tabs: list[dict[str, str]] = []
        self.tabpanels: list[dict[str, str]] = []
        self.panel_element_ids: dict[str, set[str]] = {}
        self.panel_buttons: dict[str, list[dict[str, str]]] = {}
        self.figures: list[dict[str, str]] = []
        self.svgs: list[dict[str, str]] = []
        self._active_panel: tuple[int, str] | None = None
        self._in_title = False
        self._in_style = False
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag not in _VOID_TAGS:
            self.stack.append(tag)
        role = attr_map.get("role", "")
        if role == "tablist":
            self.tablists.append(attr_map)
        elif role == "tab":
            self.tabs.append(attr_map)
        elif role == "tabpanel":
            self.tabpanels.append(attr_map)
            panel_id = attr_map.get("id", "")
            self.panel_element_ids[panel_id] = set()
            self.panel_buttons[panel_id] = []
            if tag not in _VOID_TAGS:
                self._active_panel = (len(self.stack), panel_id)
        if elem_id := attr_map.get("id"):
            self.ids.append(elem_id)
            if self._active_panel is not None:
                self.panel_element_ids[self._active_panel[1]].add(elem_id)
        if tag == "a":
            href = attr_map.get("href", "")
            if href.startswith("#") and len(href) > 1:
                self.fragment_links.append(href[1:])
        elif tag == "script":
            self._in_script = True
            if src := attr_map.get("src"):
                self.script_srcs.append(src)
        elif tag == "link":
            self.link_tags.append(attr_map)
        elif tag == "style":
            self._in_style = True
        elif tag == "title":
            self._in_title = True
        elif tag == "figure":
            self.figures.append(attr_map)
        elif tag == "svg":
            self.svgs.append(attr_map)
        elif tag == "button" and self._active_panel is not None:
            self.panel_buttons[self._active_panel[1]].append(attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False
        elif tag == "style":
            self._in_style = False
        elif tag == "title":
            self._in_title = False
        if tag in _VOID_TAGS:
            self.tag_errors.append(f"unexpected closing tag </{tag}> for void element")
            return
        if not self.stack:
            self.tag_errors.append(f"unexpected closing tag </{tag}> with empty stack")
            return
        if self.stack[-1] != tag:
            self.tag_errors.append(f"mismatched </{tag}> while <{self.stack[-1]}> is open")
            return
        if self._active_panel is not None and len(self.stack) == self._active_panel[0]:
            self._active_panel = None
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_style:
            self.style_blocks.append(data)
        elif not self._in_script:
            self.text_parts.append(data)


def _parse_index() -> tuple[str, _DocsHTMLInspector]:
    raw = INDEX_HTML.read_text(encoding="utf-8")
    inspector = _DocsHTMLInspector()
    inspector.feed(raw)
    inspector.close()
    return raw, inspector


def test_docs_pages_files_exist_and_parse_cleanly() -> None:
    assert INDEX_HTML.is_file(), "docs/index.html is missing"
    assert NOJEKYLL.is_file(), "docs/.nojekyll is missing"
    assert NOJEKYLL.stat().st_size == 0, "docs/.nojekyll should be empty"
    docs_entries = sorted(p.relative_to(DOCS_DIR).as_posix() for p in DOCS_DIR.rglob("*") if p.is_file())
    assert docs_entries == [".nojekyll", "day0-rebuild.md", "handover.md", "index.html"], (
        f"Unexpected files inside published docs/ root: {docs_entries}"
    )

    raw, inspector = _parse_index()
    assert raw.lstrip().lower().startswith("<!doctype html>")
    assert not inspector.tag_errors, f"HTML tag errors: {inspector.tag_errors}"
    assert not inspector.stack, f"Unclosed HTML tags: {inspector.stack}"

    title = "".join(inspector.title_parts).strip()
    assert title, "Missing <title> content"
    assert "Ruqola" in title

    assert len(inspector.ids) == len(set(inspector.ids)), "Duplicate id attributes found"
    id_set = set(inspector.ids)
    expected_sections = {
        "overview",
        "hardware",
        "gpuq",
        "scratch",
        "quota",
        "environment",
        "notifications",
        "troubleshooting",
    }
    assert expected_sections <= id_set, f"Missing sections: {expected_sections - id_set}"

    broken_links = sorted(set(inspector.fragment_links) - id_set)
    assert not broken_links, f"Broken internal anchor links: {broken_links}"


def test_docs_html_has_accessible_tabbed_layout() -> None:
    _, inspector = _parse_index()

    assert len(inspector.tablists) == 1, f"Expected 1 tablist, got {len(inspector.tablists)}"
    assert len(inspector.tabs) == 6, f"Expected 6 tabs, got {len(inspector.tabs)}"
    assert len(inspector.tabpanels) == 6, f"Expected 6 tabpanels, got {len(inspector.tabpanels)}"

    panel_by_id = {p.get("id", ""): p for p in inspector.tabpanels}
    assert "" not in panel_by_id, "Every tabpanel must have an id"

    selected_tabs = [t for t in inspector.tabs if t.get("aria-selected") == "true"]
    assert len(selected_tabs) == 1, f"Expected 1 initially selected tab, got {len(selected_tabs)}"

    seen_controls: set[str] = set()
    for tab in inspector.tabs:
        tab_id = tab.get("id", "")
        controls = tab.get("aria-controls", "")
        href = tab.get("href", "")
        assert tab_id, f"Tab missing id: {tab}"
        assert controls in panel_by_id, f"Tab {tab_id!r} aria-controls missing panel {controls!r}"
        assert panel_by_id[controls].get("aria-labelledby") == tab_id, (
            f"Panel {controls!r} aria-labelledby must match tab {tab_id!r}"
        )
        assert tab.get("aria-selected") in {"true", "false"}
        assert href.startswith("#"), f"Tab {tab_id!r} missing hash href"
        assert len(href) > 1, f"Tab {tab_id!r} has empty hash href"
        seen_controls.add(controls)

    assert seen_controls == set(panel_by_id)

    expected_panel_sections = {
        "panel-overview": {"overview", "rules-summary", "hardware", "hopper"},
        "panel-gpuq": {
            "gpuq",
            "gpuq-quickstart",
            "gpuq-commands",
            "gpuq-rules",
            "gpuq-submit-options",
            "gpuq-sharing",
            "gpuq-modes",
            "gpuq-json",
            "gpuq-enforcement",
        },
        "panel-storage": {
            "scratch",
            "scratch-policy",
            "scratch-layout",
            "scratch-commands",
            "quota",
            "quota-limits",
            "quota-commands",
        },
        "panel-environment": {"environment", "env-vars", "env-python", "env-workflows"},
        "panel-notifications": {"notifications"},
        "panel-troubleshooting": {"troubleshooting"},
    }
    assert set(expected_panel_sections) == set(panel_by_id)
    for panel_id, required_ids in expected_panel_sections.items():
        actual_ids = inspector.panel_element_ids[panel_id]
        assert required_ids <= actual_ids, (
            f"Panel {panel_id!r} missing expected section ids: {required_ids - actual_ids}"
        )


def test_docs_html_contains_accessible_inline_svg_figures() -> None:
    _, inspector = _parse_index()

    expected_figures_by_panel = {
        "panel-overview": {"viz-hw-figure"},
        "panel-gpuq": {"viz-gpuq-rules", "viz-gpuq-sharing"},
        "panel-storage": {"viz-stor-retention", "viz-stor-quota"},
        "panel-environment": {"viz-env-layers"},
        "panel-notifications": {"viz-env-alerts"},
        "panel-troubleshooting": {"viz-triage-figure"},
    }
    figure_ids = {f.get("id", "") for f in inspector.figures if "viz-card" in f.get("class", "")}
    all_expected = {fid for ids in expected_figures_by_panel.values() for fid in ids}
    assert all_expected <= figure_ids, f"Missing viz figures: {all_expected - figure_ids}"
    for panel_id, fig_ids in expected_figures_by_panel.items():
        assert fig_ids <= inspector.panel_element_ids[panel_id], (
            f"Panel {panel_id!r} missing figures: {fig_ids - inspector.panel_element_ids[panel_id]}"
        )

    assert len(inspector.svgs) >= 20, f"Expected inline SVGs, got {len(inspector.svgs)}"
    for svg in inspector.svgs:
        assert svg.get("viewbox"), f"Inline SVG missing viewBox: {svg}"
        assert svg.get("aria-hidden") == "true" or svg.get("aria-label"), (
            f"Inline SVG missing aria-label or aria-hidden: {svg}"
        )

    triage_branches = ("all", "queue", "stop", "cuda", "disk")
    expected_triage_ids = {"viz-triage-filter", *(f"viz-triage-card-{b}" for b in triage_branches)}
    assert expected_triage_ids <= inspector.panel_element_ids["panel-troubleshooting"], (
        f"Missing triage elements: {expected_triage_ids - inspector.panel_element_ids['panel-troubleshooting']}"
    )
    triage_buttons = [
        btn
        for btn in inspector.panel_buttons["panel-troubleshooting"]
        if btn.get("data-filter")
    ]
    assert [b["data-filter"] for b in triage_buttons] == list(triage_branches)
    assert all(b.get("type") == "button" for b in triage_buttons)
    assert [b.get("aria-pressed") for b in triage_buttons] == [
        "true",
        "false",
        "false",
        "false",
        "false",
    ]


def test_docs_html_has_zero_external_cdn_dependencies() -> None:
    _, inspector = _parse_index()

    external_scripts = [s for s in inspector.script_srcs if _EXTERNAL_URL_RE.search(s)]
    assert not external_scripts, f"External <script> sources forbidden: {external_scripts}"

    external_links = [
        attrs
        for attrs in inspector.link_tags
        if _EXTERNAL_URL_RE.search(attrs.get("href", ""))
    ]
    assert not external_links, f"External <link> targets forbidden: {external_links}"

    css_text = "\n".join(inspector.style_blocks)
    assert not _CSS_EXTERNAL_RE.search(css_text), "External CSS @import or url() is forbidden"


def test_docs_html_matches_ruqola_policy_constants() -> None:
    _, inspector = _parse_index()
    text = " ".join(inspector.text_parts)

    assert MAX_RUNTIME_H == GPUQ.max_runtime_hours
    assert HALF_LIFE_H == GPUQ.half_life_hours
    assert FIFO_H == GPUQ.fifo_promotion_hours
    assert USERS.docs_url == "https://rareone0602.github.io/ruqola-server-deploy/"

    soft_num = QUOTA.soft_limit.rstrip("G")
    hard_num = QUOTA.hard_limit.rstrip("G")
    max_runtime_h = int(MAX_RUNTIME_H)
    half_life_days = int(HALF_LIFE_H // 24)
    fifo_hours = int(FIFO_H)

    required_tokens = [
        str(SCRATCH.days_to_keep),
        str(SCRATCH.days_to_notify),
        "/scratch/datasets/",
        QUOTA.soft_limit,
        f"{soft_num} GiB",
        QUOTA.hard_limit,
        f"{hard_num} GiB",
        f"{max_runtime_h} hours",
        f"{half_life_days}-day",
        f"{fifo_hours}-hour",
        ENV.cuda_home,
        ENV.cuda_bin,
        "OMP_NUM_THREADS",
        ENV.omp_num_threads,
        "CUDA_DEVICE_ORDER",
        ENV.cuda_device_order,
        "PYTHONUNBUFFERED",
        ENV.pythonunbuffered,
        "/etc/profile.d/ruqola.sh",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "HF_XET_CACHE",
        "TORCH_HOME",
        "PIP_CACHE_DIR",
        "quota -ls",
    ]
    for token in required_tokens:
        assert token in text, f"Policy token missing from docs/index.html: {token!r}"


def test_docs_html_documents_v2_gpuq_commands_and_flags() -> None:
    _, inspector = _parse_index()
    text = " ".join(inspector.text_parts)

    required = [
        "gpuq submit",
        "gpuq shell",
        "gpuq status",
        "gpuq why",
        "gpuq share",
        "gpuq history",
        "gpuq kill",
        "--max-share",
        "75",
        "gpuq status --json",
        "gpuq share --json",
        "--notify",
        "--detach",
        "--name",
        "--command",
        "--devices",
    ]
    for item in required:
        assert item in text, f"Missing v2 gpuq documentation item: {item!r}"


def test_docs_contain_no_retired_interfaces_or_personal_addresses() -> None:
    retired_patterns = [
        "scratch-status",
        "gpuq audit",
        "gpuq quota",
        "gpuq config",
        "bin/gq",
        "submit -t",
        "submit --queue",
        "kill --job-id",
        "gmail.com",
        "/scratch/datasets/.cache/huggingface",
        "pam_env.conf",
        "hf_token_path",
        "uv_cache_dir",
        "triton_cache_dir",
        "openblas_num_threads",
        "mkl_num_threads",
        "numexpr_num_threads",
        "tokenizers_parallelism",
    ]

    html_raw = INDEX_HTML.read_text(encoding="utf-8")
    html_lower = html_raw.lower()
    for forbidden in retired_patterns:
        assert forbidden not in html_lower, f"Forbidden text in docs/index.html: {forbidden!r}"

    # Also verify no standalone legacy `gq` alias or non-local `quota -s` appears.
    assert not re.search(r"\bquota -s\b", html_raw), (
        "Non-local `quota -s` found in docs/index.html; use `quota -ls`"
    )
    _, inspector = _parse_index()
    visible_text = " ".join(inspector.text_parts)
    assert not re.search(r"\bgq\b", visible_text), "Retired `gq` alias found in docs/index.html"

    for doc_path in (DAY0_MD, HANDOVER_MD, README_MD):
        assert doc_path.is_file(), f"Missing documentation file: {doc_path}"
        content_lower = doc_path.read_text(encoding="utf-8").lower()
        for forbidden in (
            "gmail.com",
            "scratch-status",
            "bin/gq",
            "/scratch/datasets/.cache/huggingface",
            "pam_env.conf",
            "hf_token_path",
        ):
            assert forbidden not in content_lower, (
                f"Forbidden text in {doc_path.name}: {forbidden!r}"
            )
