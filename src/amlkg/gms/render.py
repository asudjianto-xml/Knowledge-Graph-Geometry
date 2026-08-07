"""Render the AML knowledge graph as a markdown document for GEODE ingest.

GEODE's deterministic regex ingester is table-native: every data row becomes
``(entity, has_<column>, value)`` triples plus an exact-numeric register entry
for numeric cells. The AML data is already tabular (``SyntheticDataset`` frames),
so this rendering is faithful and lossless --- the customer/counterparty/account
profile that the plausibility (cap) and tension (u-space) signals stand on.

The transactional *flow* (the ``sent_to`` chains holonomy reads) is NOT rendered
here --- it is derived separately in :mod:`amlkg.gms.flow` and appended to the
GEODE-cleaned triple set, because a flow cycle is not a table row.

Entity ids are kept verbatim (``C001``, ``P002``, ``A001``); GEODE lowercases
them on ingest, so downstream code must canonicalize the same way (lowercase).
"""

from __future__ import annotations

from amlkg.data.synthetic import SyntheticDataset


def _risk_band(score: float) -> str:
    if score >= 0.70:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def _age_band(age_days: float) -> str:
    return "new" if age_days <= 90 else "established"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([line, sep, *body])


def build_aml_markdown(ds: SyntheticDataset) -> str:
    """Serialize the dataset profile tables to a GEODE-ingestable markdown doc.

    The relation a column yields is ``has_<column-name>``; column names are chosen
    so the emitted relations read cleanly (``has_country``, ``has_risk_band``,
    ``has_expected_naics``). Numeric cells (``expected_monthly_volume``,
    ``risk_score``, ``age_days``) also land in the exact-numeric register.
    """
    parts: list[str] = ["# AML Knowledge Graph", ""]

    # --- Customers: the declared profile (what is normal for this customer) ---
    parts += ["## Customers", ""]
    crows = []
    for _, c in ds.customers.iterrows():
        crows.append([
            c["customer_id"],
            c["naics"] or "none",
            (c["expected_counterparty_naics"] or "none").replace(",", " "),
            (c["expected_geographies"] or "none").replace(",", " "),
            str(c["segment"]).lower().replace(" ", "_"),
            int(c["expected_monthly_volume"]),
        ])
    # NB: the entity column must be ``customer_id``. GEODE's table parser prefers a
    # column literally named "segment"/"product"/etc as the entity, which would
    # collapse every customer in a tier onto one node -- so the tier column is
    # named ``segment_tier`` to keep ``customer_id`` (the first label) as the head.
    parts.append(_table(
        ["customer_id", "naics", "expected_naics", "expected_geo",
         "segment_tier", "expected_monthly_volume"], crows))
    parts.append("")

    # --- Counterparties: the observed attributes of who customers pay ---
    parts += ["## Counterparties", ""]
    prows = []
    for _, p in ds.counterparties.iterrows():
        prows.append([
            p["counterparty_id"],
            str(p["country"]).lower(),
            p["naics"] or "none",
            _risk_band(float(p["risk_score"])),
            _age_band(float(p["age_days"])),
            float(p["risk_score"]),
            int(p["age_days"]),
            int(p["adverse_media"]),
        ])
    parts.append(_table(
        ["counterparty_id", "country", "naics", "risk_band", "age_band",
         "risk_score", "age_days", "adverse_media"], prows))
    parts.append("")

    # --- Accounts: ownership backbone ---
    parts += ["## Accounts", ""]
    arows = [[a["account_id"], a["customer_id"],
              str(a["account_type"]).lower()]
             for _, a in ds.accounts.iterrows()]
    parts.append(_table(["account_id", "owner_customer", "account_type"], arows))
    parts.append("")

    # --- Schema declarations: supervision for tension / contradiction (u-space).
    # A customer has one home geography and one declared NAICS (functional); the
    # risk bands are mutually exclusive. Without these the tension gate calibrates
    # inert and plausibility (the expected_* caps) carries the contradiction load.
    parts += ["## Schema", ""]
    parts += [
        "- has_country is_functional counterparty",
        "- has_risk_band is_functional counterparty",
        "- has_age_band is_functional counterparty",
        "- low opposite_of high",
        "- new opposite_of established",
        "",
    ]
    return "\n".join(parts)


def write_aml_markdown(ds: SyntheticDataset, path: str) -> str:
    md = build_aml_markdown(ds)
    with open(path, "w") as fh:
        fh.write(md)
    return path
