-- STEP 7d: Monthly news counts from WEB LINKS only (Option B), every other day, 2015-2026.
-- Headlines exist in GDELT only from September 2019, links exist for all years.
-- In links, words are separated by - _ / . so [^a-z] is used instead of \b for whole words.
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
    REGEXP_CONTAINS(url, r'palm(-|_|\+|%20)?oil|sawit|aceite-de-palma|huile-de-palme|palmoel|olio-di-palma|oleo-de-palma') AS palm,
    REGEXP_CONTAINS(url, r'crude|brent|[^a-z]wti[^a-z]|opec|oil(-|_)?prices?|petroleo|petrole|rohoel|oelpreis|petrolio|greggio|minyak-mentah|harga-minyak') AS crude,
    REGEXP_CONTAINS(url, r'[^a-z]ban(s|ned)?[^a-z]|export|levy|[^a-z]tax(es)?[^a-z]|shortage|drought|el-nino|flood|larangan|ekspor|pungutan|kekeringan|prohib|interdi|verbot|divieto|proibi') AS palm_risk_word,
    REGEXP_CONTAINS(url, r'[^a-z]cuts?[^a-z]|output|production|supply|sanction|embargo|attack|[^a-z]war[^a-z]|strike|outage|disruption|shortage|recorte|kuerzung|taglio|pemangkasan') AS crude_risk_word
  FROM (
    SELECT
      DATE(_PARTITIONTIME) AS day,
      LOWER(DocumentIdentifier) AS url,
      SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone
    FROM `gdelt-bq.gdeltv2.gkg_partitioned`
    WHERE _PARTITIONTIME BETWEEN TIMESTAMP("2015-01-01") AND TIMESTAMP("2026-11-30")
      AND MOD(EXTRACT(DAY FROM _PARTITIONTIME), 2) = 1
  )
)
GROUP BY month
ORDER BY month
