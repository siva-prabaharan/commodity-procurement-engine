-- STEP 7b: Sampling test 2 (April 2022).
-- Compares all 30 days, 8 sampled days (1st, 5th, ... 29th) and every other day (1st, 3rd, 5th, ... 29th).
-- Signals: attention (share of all news), risk (share of commodity headlines with risk words), mood (average tone).
WITH base AS (
  SELECT
    DATE(_PARTITIONTIME) AS day,
    LOWER(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>')) AS title,
    LOWER(DocumentIdentifier) AS url,
    SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE _PARTITIONTIME BETWEEN TIMESTAMP("2022-04-01") AND TIMESTAMP("2022-04-30")
),
flagged AS (
  SELECT
    EXTRACT(DAY FROM day) IN (1, 5, 9, 13, 17, 21, 25, 29) AS sampled,
    MOD(EXTRACT(DAY FROM day), 2) = 1 AS every_other_day,
    tone,
    (REGEXP_CONTAINS(url, r'palm(-|_|\+|%20)?oil')
      OR REGEXP_CONTAINS(title, r'palm\s?oil|sawit|aceite de palma|huile de palme|palmöl|olio di palma|óleo de palma')) AS palm,
    REGEXP_CONTAINS(title, r'crude|brent|\bwti\b|opec|oil price|petróleo|pétrole|rohöl|ölpreis|petrolio|greggio|minyak mentah|harga minyak') AS crude,
    REGEXP_CONTAINS(title, r'\bban(s|ned)?\b|export|levy|\btax(es)?\b|shortage|drought|el ni[ñn]o|flood|larangan|ekspor|pungutan|kekeringan|prohib|interdi|verbot|divieto|proibi') AS palm_risk_word,
    REGEXP_CONTAINS(title, r'\bcut|output|production|supply|sanction|embargo|attack|\bwar\b|strike|outage|disruption|shortage|recorte|baisse de production|kürzung|taglio|pemangkasan') AS crude_risk_word
  FROM base
)
SELECT
  method,
  COUNT(*) AS all_articles,
  COUNTIF(palm) AS palm_articles,
  ROUND(100 * COUNTIF(palm) / COUNT(*), 4) AS palm_attention_pct,
  ROUND(100 * COUNTIF(palm AND palm_risk_word) / NULLIF(COUNTIF(palm), 0), 1) AS palm_risk_pct,
  ROUND(AVG(IF(palm, tone, NULL)), 2) AS palm_tone,
  COUNTIF(crude) AS crude_articles,
  ROUND(100 * COUNTIF(crude) / COUNT(*), 4) AS crude_attention_pct,
  ROUND(100 * COUNTIF(crude AND crude_risk_word) / NULLIF(COUNTIF(crude), 0), 1) AS crude_risk_pct,
  ROUND(AVG(IF(crude, tone, NULL)), 2) AS crude_tone
FROM (
  SELECT 'A: all 30 days' AS method, * FROM flagged
  UNION ALL
  SELECT 'B: 8 sampled days' AS method, * FROM flagged WHERE sampled
  UNION ALL
  SELECT 'C: every other day' AS method, * FROM flagged WHERE every_other_day
)
GROUP BY method
ORDER BY method
