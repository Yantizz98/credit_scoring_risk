-- Не подменяем медианой пропуски до разделения на train/test:
-- параметры заполнения будут обучаться только на обучающей части.
INSERT INTO cleaned.credit_applications (
    source_row_id, target, revolving_utilization, age, late_30_59,
    debt_ratio, monthly_income, open_credit_lines, late_90,
    real_estate_loans, late_60_89, dependents
)
SELECT
    source_row_id,
    target::SMALLINT,
    NULLIF(revolving_utilization, '')::DOUBLE PRECISION,
    CASE WHEN NULLIF(age, '')::DOUBLE PRECISION > 0
         THEN age::DOUBLE PRECISION ELSE NULL END,
    NULLIF(late_30_59, '')::DOUBLE PRECISION,
    NULLIF(debt_ratio, '')::DOUBLE PRECISION,
    NULLIF(monthly_income, '')::DOUBLE PRECISION,
    NULLIF(open_credit_lines, '')::DOUBLE PRECISION,
    NULLIF(late_90, '')::DOUBLE PRECISION,
    NULLIF(real_estate_loans, '')::DOUBLE PRECISION,
    NULLIF(late_60_89, '')::DOUBLE PRECISION,
    NULLIF(dependents, '')::DOUBLE PRECISION
FROM raw.credit_applications;

-- Возраст оставляем для оценки качества и группового аудита,
-- но не включаем в набор признаков, на которых обучается модель.
INSERT INTO features.credit_applications (
    source_row_id, target, revolving_utilization, late_30_59, debt_ratio,
    monthly_income, open_credit_lines, late_90, real_estate_loans,
    late_60_89, dependents, total_late_payments, monthly_income_missing,
    dependents_missing, age_for_audit
)
SELECT
    source_row_id, target, revolving_utilization, late_30_59, debt_ratio,
    monthly_income, open_credit_lines, late_90, real_estate_loans,
    late_60_89, dependents,
    COALESCE(late_30_59, 0) + COALESCE(late_60_89, 0) + COALESCE(late_90, 0),
    CASE WHEN monthly_income IS NULL THEN 1 ELSE 0 END,
    CASE WHEN dependents IS NULL THEN 1 ELSE 0 END,
    age
FROM cleaned.credit_applications;

