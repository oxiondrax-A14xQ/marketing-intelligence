-- Run against PostgreSQL. Executed automatically by docker-compose on
-- first boot (mounted into /docker-entrypoint-initdb.d).

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS analytics;
CREATE SCHEMA IF NOT EXISTS models;
