SELECT 'raw' AS layer, COUNT(*) AS rows_count FROM raw.credit_applications
UNION ALL
SELECT 'cleaned', COUNT(*) FROM cleaned.credit_applications
UNION ALL
SELECT 'features', COUNT(*) FROM features.credit_applications;

SELECT target, COUNT(*) AS rows_count
FROM features.credit_applications
GROUP BY target ORDER BY target;

SELECT
    COUNT(*) FILTER (WHERE monthly_income IS NULL) AS missing_monthly_income,
    COUNT(*) FILTER (WHERE age IS NULL) AS missing_or_invalid_age
FROM cleaned.credit_applications;
