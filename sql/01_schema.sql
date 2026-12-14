CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;

-- Raw сохраняет исходные значения в текстовом виде, включая пропуски.
CREATE TABLE IF NOT EXISTS raw.credit_applications (
    source_row_id BIGINT PRIMARY KEY,
    target TEXT NOT NULL,
    revolving_utilization TEXT,
    age TEXT,
    late_30_59 TEXT,
    debt_ratio TEXT,
    monthly_income TEXT,
    open_credit_lines TEXT,
    late_90 TEXT,
    real_estate_loans TEXT,
    late_60_89 TEXT,
    dependents TEXT
);

CREATE TABLE IF NOT EXISTS cleaned.credit_applications (
    source_row_id BIGINT PRIMARY KEY,
    target SMALLINT NOT NULL CHECK (target IN (0, 1)),
    revolving_utilization DOUBLE PRECISION,
    age DOUBLE PRECISION,
    late_30_59 DOUBLE PRECISION,
    debt_ratio DOUBLE PRECISION,
    monthly_income DOUBLE PRECISION,
    open_credit_lines DOUBLE PRECISION,
    late_90 DOUBLE PRECISION,
    real_estate_loans DOUBLE PRECISION,
    late_60_89 DOUBLE PRECISION,
    dependents DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS features.credit_applications (
    source_row_id BIGINT PRIMARY KEY,
    target SMALLINT NOT NULL CHECK (target IN (0, 1)),
    revolving_utilization DOUBLE PRECISION,
    late_30_59 DOUBLE PRECISION,
    debt_ratio DOUBLE PRECISION,
    monthly_income DOUBLE PRECISION,
    open_credit_lines DOUBLE PRECISION,
    late_90 DOUBLE PRECISION,
    real_estate_loans DOUBLE PRECISION,
    late_60_89 DOUBLE PRECISION,
    dependents DOUBLE PRECISION,
    total_late_payments DOUBLE PRECISION,
    monthly_income_missing SMALLINT NOT NULL,
    dependents_missing SMALLINT NOT NULL,
    age_for_audit DOUBLE PRECISION
);

