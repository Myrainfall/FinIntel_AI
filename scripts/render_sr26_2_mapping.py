"""Render finintel/governance/sr26_2_mapping.yaml to docs/SR_26_2_MAPPING.md (single source of truth)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
m = yaml.safe_load((ROOT / "finintel/governance/sr26_2_mapping.yaml").read_text())
s = m["source"]
L = ["# SR 26-2 regulatory mapping", "", "_Generated from `finintel/governance/sr26_2_mapping.yaml` by `scripts/render_sr26_2_mapping.py`._", "",
     f"**Source:** {s['letter']} — issued by {s['issued_by']}. Supersedes {', '.join(s['supersedes'])}.",
     f"Letter: {s['letter_url']} · Guidance: {s['guidance_url']} · Local copy of the text: `{s['local_copy']}` (retrieved {s['retrieved']}).", "",
     f"_{m['how_to_read']}_", "", "## Applicability", ""] + [f"- {n}" for n in m["applicability_notes"]] + [
     "", "Category boundary (traditional / non-generative AI / generative / agentic): [SR_26_2_APPLICABILITY.md](SR_26_2_APPLICABILITY.md).", "",
     "## Summary table", "", "| ID | Area | Regulatory expectation | Our implementation choice | Application functionality |", "|---|---|---|---|---|"] + [
     f"| {r['id']} | {r['area']} | {r['regulatory_expectation']} | {r['implementation_choice']} | {r['app_functionality']} |" for r in m["mappings"]] + [
     "", "Every quote below is verified against the downloaded official text by `tests/test_governance.py::test_mapping_quotes_appear_in_official_text`.", "",
     "## Mapping", ""]
for r in m["mappings"]:
    L += [f"### {r['id']} — {r['area']} ({r['section']})", "", f"> {r['quote']}", "",
          f"**Regulatory expectation (paraphrase of guidance):** {r['regulatory_expectation']}", "",
          f"**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** {r['implementation_choice']}", "",
          f"**Where in the application:** {r['app_functionality']}", "",
          "**Evidence:** " + ", ".join(f"`{e}`" for e in r["evidence"]), "", f"**Remaining gaps:** {r['gaps']}", ""]
(ROOT / "docs/SR_26_2_MAPPING.md").write_text("\n".join(L))
print("rows", len(m["mappings"]))
