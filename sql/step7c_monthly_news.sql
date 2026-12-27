-- STEP 7c: Monthly news counts, every other day (odd dates), for one period.
-- Change the two dates in the WHERE line to run another period.
-- Output: one row per month with raw counts; the shares are calculated later in Python.
SELECT
  FORMAT_DATE('%Y-%m', day) AS month,
  COUNT(DISTINCT day) AS days_read,
  COUNT(*) AS all_articles,
  COUNTIF(palm) AS palm_articles,
  COUNTIF(palm AND palm_risk_word) AS palm_risk_articles,
  ROUND(AVG(IF(palm, tone, NULL)), 3) AS palm_tone,
  COUNTIF(crude) AS crude_articles,
  COUNTIF(crude AND crude_risk_word) AS crude_risk_articles,
  ROUND(AVG(IF(crude, tone, NULL)), 3) AS crude_tone
FROM (
  SELECT
    day,
    tone,
    (REGEXP_CONTAINS(url, r'palm(-|_|\+|%20)?oil')
      OR REGEXP_CONTAINS(title, r'palm\s?oil|sawit|aceite de palma|huile de palme|palmöl|olio di palma|óleo de palma')) AS palm,
    REGEXP_CONTAINS(title, r'crude|brent|\bwti\b|opec|oil price|petróleo|pétrole|rohöl|ölpreis|petrolio|greggio|minyak mentah|harga minyak') AS crude,
    REGEXP_CONTAINS(title, r'\bban(s|ned)?\b|export|levy|\btax(es)?\b|shortage|drought|el ni[ñn]o|flood|larangan|ekspor|pungutan|kekeringan|prohib|interdi|verbot|divieto|proibi') AS palm_risk_word,
    REGEXP_CONTAINS(title, r'\bcut|output|production|supply|sanction|embargo|attack|\bwar\b|strike|outage|disruption|shortage|recorte|baisse de production|kürzung|taglio|pemangkasan') AS crude_risk_word
  FROM (
    SELECT
      DATE(_PARTITIONTIME) AS day,
      LOWER(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>')) AS title,
      LOWER(DocumentIdentifier) AS url,
      SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone
    FROM `gdelt-bq.gdeltv2.gkg_partitioned`
    WHERE _PARTITIONTIME BETWEEN TIMESTAMP("2022-01-01") AND TIMESTAMP("2022-12-31")
      AND MOD(EXTRACT(DAY FROM _PARTITIONTIME), 2) = 1
  )
)
GROUP BY month
ORDER BY month
