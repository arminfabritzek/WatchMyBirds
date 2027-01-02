"""Current station observations, independent of photo selection and event review."""

from __future__ import annotations

import sqlite3


def has_facts(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'current_human_label_facts'"
        ).fetchone()
        is not None
    )


def fact_sql(
    conn: sqlite3.Connection,
    axis: str,
    column: str = "answer_value",
    *,
    detection: str = "d",
    image: str = "i",
    scope: str = "object",
) -> str:
    if not has_facts(conn):
        return "NULL"
    subject = (
        f"f.detection_id = {detection}.detection_id"
        if scope == "object"
        else f"f.image_filename = {image}.filename"
    )
    return (
        f"(SELECT f.{column} FROM current_human_label_facts f WHERE {subject} "
        f"AND f.scope = '{scope}' AND f.fact_type = '{axis}' LIMIT 1)"
    )


def identity_sql(
    conn: sqlite3.Connection, fallback: str, *, detection: str = "d"
) -> str:
    answer = fact_sql(conn, "species_identity", detection=detection)
    species = fact_sql(conn, "species_identity", "species_key", detection=detection)
    return f"""CASE WHEN {answer} IN ('unknown', 'wrong') THEN 'Unknown_species'
        WHEN {answer} IN ('confirmed', 'corrected') THEN REPLACE({species}, ' ', '_')
        ELSE {fallback} END"""


REFUTED_SQL = """refuted_species AS MATERIALIZED (
        SELECT DISTINCT REPLACE(proposal_species_key, ' ', '_') AS species
        FROM current_human_label_facts
        WHERE fact_type = 'species_identity' AND answer_value = 'wrong'
            AND proposal_species_key IS NOT NULL
    )"""
WARNING_SQL = """COALESCE(review_reason, CASE
            WHEN origin = 'automatic' AND proposed_species IN (SELECT species FROM refuted_species)
                THEN 'History hint: an earlier proposal of this species was refuted'
            END)"""


def recreate_observations_view(conn: sqlite3.Connection) -> None:
    """Rebuild the current object projection at application startup.

    Join current answer axes by indexed subject IDs so an outer image/date filter
    does not rebuild the entire answer history. The unique subject and successor
    indexes guarantee one current fact per axis, including retracted chains.
    """
    conn.execute("DROP VIEW IF EXISTS current_observations")
    conn.execute(f"""
    CREATE VIEW current_observations AS
    WITH {REFUTED_SQL}, proposals AS (
        SELECT 'detection:' || d.detection_id AS object_key, d.detection_id,
            NULL AS manual_object_id, d.image_filename, i.timestamp,
            i.source_id, COALESCE(s.type, 'unknown') AS source_type,
            i.classifier_model_id, i.ptz_origin, COALESCE(i.original_present, 1) AS original_present,
            d.status, d.score, d.od_confidence, d.bbox_quality,
            d.unknown_score, c.cls_confidence, d.is_favorite, d.quality_gallery_ok,
            d.thumbnail_path, d.is_gallery_eligible, d.aesthetic_score, d.decision_state, d.decision_level, d.decision_reasons,
            sf.answer_value AS answer,
            sf.created_at AS answered_at, pf.answer_value AS presence,
            EXISTS(SELECT 1 FROM current_human_label_facts cf
                WHERE cf.subject_id = ls.subject_id) AS has_current_answer,
            REPLACE(CASE WHEN sf.answer_value IN ('confirmed', 'corrected') THEN sf.species_key
                ELSE COALESCE(c.cls_class_name, d.od_class_name) END, ' ', '_') AS proposed_species,
            CASE WHEN sf.answer_value IN ('confirmed', 'corrected') THEN 'human'
                 ELSE 'automatic' END AS origin
        FROM detections d JOIN images i ON i.filename = d.image_filename
        LEFT JOIN sources s ON s.source_id = i.source_id
        LEFT JOIN classifications c ON c.detection_id = d.detection_id
            AND c.rank = 1 AND COALESCE(c.status, 'active') = 'active'
        LEFT JOIN label_subjects ls ON ls.detection_id = d.detection_id AND ls.scope = 'object'
        LEFT JOIN human_label_facts sf ON sf.subject_id = ls.subject_id
            AND sf.fact_type = 'species_identity' AND sf.assertion_state = 'asserted'
            AND NOT EXISTS (SELECT 1 FROM human_label_facts successor
                WHERE successor.supersedes_fact_id = sf.fact_id)
        LEFT JOIN human_label_facts pf ON pf.subject_id = ls.subject_id
            AND pf.fact_type = 'bird_presence' AND pf.assertion_state = 'asserted'
            AND NOT EXISTS (SELECT 1 FROM human_label_facts successor
                WHERE successor.supersedes_fact_id = pf.fact_id)
        UNION ALL
        SELECT 'manual:' || m.manual_object_id, NULL, m.manual_object_id, m.image_filename,
            i.timestamp, i.source_id, COALESCE(s.type, 'unknown'),
            i.classifier_model_id, i.ptz_origin, COALESCE(i.original_present, 1),
            m.status, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, NULL, NULL, NULL,
            CASE WHEN m.species_state = 'unknown' THEN 'unknown' ELSE 'corrected' END,
            m.updated_at, 'present', 1, REPLACE(m.species_key, ' ', '_'), 'human'
        FROM manual_objects m JOIN images i ON i.filename = m.image_filename
        LEFT JOIN sources s ON s.source_id = i.source_id
    ), evidence AS (
        SELECT *, CASE WHEN origin != 'automatic' THEN NULL
            WHEN decision_reasons LIKE '%"FALSE_POSITIVE_REGION"%'
                THEN 'False-alarm area on the camera map: check whether this is a bird'
            WHEN COALESCE(decision_state, '') != 'confirmed'
                OR COALESCE(NULLIF(decision_level, ''), 'species') != 'species'
                THEN 'Species uncertain: automatic decision is unresolved' ||
                    CASE WHEN COALESCE(decision_reasons, '[]') != '[]'
                        THEN ': ' || decision_reasons ELSE '' END
            ELSE NULL END AS review_reason
        FROM proposals
    ), assessed AS (
        SELECT *,
            (status = 'active' AND COALESCE(presence, '') != 'absent') AS active,
            (answer IS NOT NULL OR COALESCE(presence, '') = 'absent') AS answered,
            COALESCE((status = 'active' AND COALESCE(presence, '') != 'absent'
                AND NULLIF(TRIM(proposed_species), '') IS NOT NULL
                AND proposed_species != 'Unknown_species'
                AND CASE WHEN answer IS NOT NULL
                    THEN answer IN ('confirmed', 'corrected')
                    ELSE decision_state = 'confirmed'
                        AND COALESCE(NULLIF(decision_level, ''), 'species') = 'species'
                END), 0) AS admitted
        FROM evidence
    ), observations AS (
        SELECT *, {WARNING_SQL} AS warning,
            CASE WHEN admitted AND active
            THEN proposed_species ELSE 'Unknown_species' END AS species_key,
            (active AND presence = 'present' AND NOT admitted) AS unknown_bird
        FROM assessed
    )
    SELECT * FROM observations
    """)


def counted_observations_sql(
    conn: sqlite3.Connection, source: str = "current_observations"
) -> str:
    """Live observations with weight 1, plus those nightly thinning removed.

    Thinned observations survive only as counts in ``observation_rollups``.
    They are never active, answered or missing an original, so open-case and
    missing-original counts stay live-only. ``last_timestamp`` is the latest
    capture a row stands for. Use ``SUM(weight)`` instead of ``COUNT(*)``.
    Databases still being recovered may lack the rollup; they count live rows.
    """
    live = f"""SELECT species_key, timestamp, timestamp AS last_timestamp, origin,
        active, admitted, answered, unknown_bird, original_present,
        classifier_model_id, image_filename, 1 AS weight
        FROM {source}"""
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observation_rollups'"
    ).fetchone():
        return live
    return f"""{live}
        UNION ALL
        SELECT species_key, first_timestamp, last_timestamp, 'automatic', 0,
        admitted, 0, unknown_bird, 1,
        CASE WHEN model_missing THEN NULL ELSE classifier_model_id END, NULL,
        objects
        FROM observation_rollups"""


def selection_sql(selection: dict[str, str] | None = None) -> tuple[str, list[str]]:
    selection = selection or {}
    clauses = ["1"]
    params: list[str] = []
    day = "CASE WHEN substr(timestamp, 5, 1) = '-' THEN substr(timestamp, 1, 10) ELSE substr(timestamp, 1, 4) || '-' || substr(timestamp, 5, 2) || '-' || substr(timestamp, 7, 2) END"
    for key, op in (("start", ">="), ("end", "<=")):
        if selection.get(key):
            clauses.append(f"{day} {op} ?")
            params.append(selection[key])
    return " AND ".join(clauses), params


def species_summaries(
    conn: sqlite3.Connection,
    selection: dict[str, str] | None = None,
    *,
    source: str = "current_observations",
) -> list[dict]:
    where, params = selection_sql(selection)
    rows = [
        dict(row)
        for row in conn.execute(
            f"""
        WITH selected AS (SELECT *, ({where}) AS in_period
            FROM ({counted_observations_sql(conn, source)}))
        SELECT species_key,
            COALESCE(SUM(CASE WHEN in_period THEN weight END), 0) AS observation_count,
            COALESCE(SUM(CASE WHEN in_period AND origin = 'human' THEN weight END), 0) AS human_count,
            COALESCE(SUM(CASE WHEN in_period AND origin = 'automatic' THEN weight END), 0) AS automatic_count,
            0 AS legacy_count,
            MIN(CASE WHEN in_period THEN timestamp END) AS first_seen,
            MAX(CASE WHEN in_period THEN last_timestamp END) AS last_seen,
            MAX(CASE WHEN origin = 'human' THEN timestamp END) AS archive_last_seen,
            COUNT(DISTINCT CASE WHEN in_period THEN substr(REPLACE(timestamp, '-', ''), 1, 8) END) AS days,
            COUNT(DISTINCT CASE WHEN in_period AND origin = 'human' THEN substr(REPLACE(timestamp, '-', ''), 1, 8) END) AS human_days,
            COUNT(DISTINCT CASE WHEN in_period AND origin = 'automatic' THEN substr(REPLACE(timestamp, '-', ''), 1, 8) END) AS automatic_days,
            COUNT(DISTINCT CASE WHEN in_period AND original_present = 0 THEN image_filename END) AS missing_originals
        FROM selected WHERE species_key != 'Unknown_species'
        GROUP BY species_key HAVING observation_count > 0 OR archive_last_seen IS NOT NULL
        ORDER BY species_key
    """,
            params,
        )
    ]
    for row in rows:
        for key in ("first_seen", "last_seen", "archive_last_seen"):
            value = str(row.get(key) or "").replace("-", "")
            row[key + "_date"] = (
                f"{value[:4]}-{value[4:6]}-{value[6:8]}" if len(value) >= 8 else ""
            )
    return rows
