"""Triple adapter from ``amlkg``'s symbolic KG to ``kge.TripleFactory``.

This is the first integration step for the geometric backend: expose the AML
graph as typed triples over one shared vocabulary so the ``kge`` package can
train relation-aware embedding operators on top of the existing symbolic layer.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from amlkg.entity_resolution import LINK_RELS
from amlkg.gms.flow import closure_triples, flow_triples
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.typologies.base import MatchResult

try:  # pragma: no cover - exercised through build_triple_factory when installed
    from kge import TripleFactory
except ImportError:  # pragma: no cover - optional dependency
    TripleFactory = None  # type: ignore[assignment]

Triple = tuple[str, str, str]

_RISK_BANDS = (
    (0.70, "high"),
    (0.40, "medium"),
)

# Jurisdiction risk tier — standard AML reference data, emitted as a first-class
# entity attribute so the operator learns it and the region calculus can use it.
_HIGH_RISK_GEO = {"highriskland", "offshorecenter", "traderiskhub"}
_MEDIUM_RISK_GEO = {"china", "vietnam", "mexico"}


def _geo_risk_band(country: str) -> str:
    c = str(country).strip().lower().replace(" ", "_")
    if c in _HIGH_RISK_GEO:
        return "high"
    if c in _MEDIUM_RISK_GEO:
        return "medium"
    return "low"

_RELATION_MAP = {
    "SHARES_ADDRESS_WITH": "shares_address",
    "SHARES_SIGNER_WITH": "shares_signer",
    "SHARES_PHONE_WITH": "shares_phone",
    "SHARES_OWNER_WITH": "shares_owner",
    "SAME_AS": "same_as",
    "RELATED_TO": "related_to",
    "OWNED_BY_SPOUSE_OF_EXECUTIVE": "related_to",
}


def _ent(value: str) -> str:
    """Normalize entity ids to the lowercased bare form used by ``gms``."""
    return str(value).split(":", 1)[-1].strip().lower()


def _lit(prefix: str, value: object) -> str:
    """Build a normalized literal node id in the shared entity vocabulary."""
    text = str(value).strip().lower().replace(" ", "_")
    return f"{prefix}:{text}"


def _risk_band(score: float) -> str:
    for threshold, band in _RISK_BANDS:
        if score >= threshold:
            return band
    return "low"


def _append(triples: set[Triple], head: str, relation: str, tail: str) -> None:
    if head and relation and tail:
        triples.add((head, relation, tail))


def _customer_attribute_triples(kg: TransactionKG) -> set[Triple]:
    triples: set[Triple] = set()
    for _, row in kg.customers.iterrows():
        customer = _ent(row["customer_id"])
        naics = str(row.get("naics") or "").strip()
        if naics:
            _append(triples, customer, "has_naics", _lit("naics", naics))
        segment = str(row.get("segment") or "").strip()
        if segment:
            _append(triples, customer, "assigned_segment", _lit("segment", segment))
    return triples


def _counterparty_attribute_triples(kg: TransactionKG) -> set[Triple]:
    triples: set[Triple] = set()
    for _, row in kg.counterparties.iterrows():
        counterparty = _ent(row["counterparty_id"])
        country = str(row.get("country") or "").strip()
        if country:
            _append(triples, counterparty, "has_country", _lit("country", country))
            _append(triples, counterparty, "has_geo_risk_band", _lit("geo_risk_band", _geo_risk_band(country)))
        naics = str(row.get("naics") or "").strip()
        if naics:
            _append(triples, counterparty, "has_naics", _lit("naics", naics))
        risk_score = float(row.get("risk_score", 0.0))
        _append(triples, counterparty, "has_risk_band", _lit("risk_band", _risk_band(risk_score)))
        age_days = float(row.get("age_days", 0.0))
        age_band = "new" if age_days <= 90 else "established"
        _append(triples, counterparty, "has_age_band", _lit("age_band", age_band))
    return triples


_CTR_THRESHOLD = 5_000.0        # reporting-threshold used for the near-threshold band
_CTR_BAND = 1_000.0


def _degree_band(n: int) -> str:
    if n >= 50:
        return "high"
    if n >= 10:
        return "medium"
    return "low"


def _account_statistic_triples(kg: TransactionKG) -> set[Triple]:
    """Derived account statistics quantized into band literals — the graph-statistic
    features (fan-out, fan-in, near-threshold amount clustering) represented as
    queryable triples, exactly as ``risk_score`` becomes ``has_risk_band``."""
    triples: set[Triple] = set()
    tx = kg.transactions
    for _, row in kg.accounts.iterrows():
        acct = _ent(row["account_id"])
        aid = str(row["account_id"])
        out = tx[(tx.src_type == "Account") & (tx.src_id == aid)]
        inn = tx[(tx.dst_type == "Account") & (tx.dst_id == aid)]
        _append(triples, acct, "has_fanout_band", _lit("fanout_band", _degree_band(out.dst_id.nunique())))
        _append(triples, acct, "has_inflow_band", _lit("inflow_band", _degree_band(inn.src_id.nunique())))
        amts = out.amount.astype(float)
        if len(amts):
            share = float(((amts >= _CTR_THRESHOLD - _CTR_BAND) & (amts < _CTR_THRESHOLD)).mean())
            band = "near_threshold" if share >= 0.5 else "normal"
            _append(triples, acct, "has_amount_band", _lit("amount_band", band))
    return triples


def _ownership_triples(kg: TransactionKG) -> set[Triple]:
    triples: set[Triple] = set()
    for _, row in kg.accounts.iterrows():
        customer = _ent(row["customer_id"])
        account = _ent(row["account_id"])
        _append(triples, customer, "owns_account", account)
        _append(triples, account, "owned_by", customer)
    return triples


def _relationship_triples(kg: TransactionKG) -> set[Triple]:
    triples: set[Triple] = set()
    symmetric = {"same_as", "related_to", "shares_address", "shares_signer", "shares_phone", "shares_owner"}
    for _, row in kg.relationships.iterrows():
        rel = str(row["rel"])
        if rel not in LINK_RELS:
            continue
        mapped = _RELATION_MAP.get(rel)
        if not mapped:
            continue
        src = _ent(node_key(row["src_type"], row["src_id"]))
        dst = _ent(node_key(row["dst_type"], row["dst_id"]))
        _append(triples, src, mapped, dst)
        if mapped in symmetric:
            _append(triples, dst, mapped, src)
    return triples


def _typology_triples(matches: Sequence[MatchResult] | None) -> set[Triple]:
    """``(customer, maps_to_typology, typology)`` from prior matcher alerts.

    Circularity warning: ``matches`` is normally the symbolic matchers' own output
    (``build_geometry_enabled_pipeline`` bootstraps it from ``run_all_matchers``).
    A store trained on these edges therefore learns to re-predict the detector it is
    fused back into, so ``geometric_plausibility`` is not independent evidence and
    must not be read as external corroboration of an alert. It cannot, by
    construction, suppress a false positive that already fired (that edge is in the
    training set). For an honest evaluation, supply ``matches`` from analyst labels
    or a held-out detector rather than the pipeline being benchmarked.
    """
    triples: set[Triple] = set()
    if not matches:
        return triples
    for match in matches:
        _append(
            triples,
            _ent(match.customer_id),
            "maps_to_typology",
            _lit("typology", match.typology_id),
        )
    return triples


def build_triples(
    kg: TransactionKG,
    *,
    matches: Sequence[MatchResult] | None = None,
    include_closures: bool = True,
) -> list[Triple]:
    """Return the deduplicated AML triple set for geometric KGE training."""
    triples: set[Triple] = set()
    triples.update(_ownership_triples(kg))
    triples.update(_customer_attribute_triples(kg))
    triples.update(_counterparty_attribute_triples(kg))
    triples.update(_relationship_triples(kg))
    triples.update(flow_triples(kg)[0])
    if include_closures:
        triples.update(closure_triples(kg))
    triples.update(_typology_triples(matches))
    return sorted(triples)


def _split_grouped_triples(
    triples: Iterable[Triple],
    *,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> tuple[list[Triple], list[Triple], list[Triple]]:
    """Deterministic relation-wise split with coverage guarantees."""
    grouped: dict[str, list[Triple]] = defaultdict(list)
    for triple in sorted(set(triples)):
        grouped[triple[1]].append(triple)

    train: list[Triple] = []
    valid: list[Triple] = []
    test: list[Triple] = []

    for rel, rows in sorted(grouped.items()):
        n = len(rows)
        if n == 1:
            train.extend(rows)
            continue
        if n == 2:
            train.append(rows[0])
            test.append(rows[1])
            continue
        if n == 3:
            train.append(rows[0])
            valid.append(rows[1])
            test.append(rows[2])
            continue

        n_train = max(1, int(round(n * train_ratio)))
        n_valid = max(1, int(round(n * valid_ratio)))
        if n_train + n_valid >= n:
            n_valid = 1
            n_train = n - 2
        train.extend(rows[:n_train])
        valid.extend(rows[n_train:n_train + n_valid])
        test.extend(rows[n_train + n_valid:])

    return train, valid, test


def build_triple_factory(
    kg: TransactionKG,
    *,
    matches: Sequence[MatchResult] | None = None,
    add_reciprocal: bool = False,
    include_closures: bool = True,
    name: str = "amlkg",
):
    """Adapt the AML knowledge graph to a ``kge.TripleFactory``.

    ``kge`` is an optional dependency for the base ``amlkg`` package. This
    function raises a targeted error if the geometric backend is not installed.
    """
    if TripleFactory is None:
        raise ImportError(
            "build_triple_factory requires the optional 'kge' package from "
            "the sibling KG-embedding project or a 'kge-geometric>=0.3.0' install."
        )

    triples = build_triples(kg, matches=matches, include_closures=include_closures)
    train, valid, test = _split_grouped_triples(triples)
    return TripleFactory(
        train=train,
        valid=valid,
        test=test,
        add_reciprocal=add_reciprocal,
        name=name,
    )


__all__ = ["Triple", "build_triples", "build_triple_factory"]
