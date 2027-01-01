{{ config(materialized='table') }}

/*
  Gold Mart: App Release Regression Monitor (`mart_release_regression`)
  Tracks churn-risk detractor rates per bank x platform x major.minor release version
  to pinpoint software releases that triggered acute customer attrition waves.
*/

with base as (
    select
        bank_id,
        display_name,
        segment,
        platform,
        app_version_minor,
        is_churn_risk,
        is_critical_churn,
        score,
        reviewed_at
    from {{ ref('mart_pit_churn_features') }}
    where app_version_minor != 'unknown'
),

agg as (
    select
        bank_id,
        display_name,
        segment,
        platform,
        app_version_minor,
        count(*) as review_count,
        avg(is_churn_risk::double) as detractor_rate,
        avg(is_critical_churn::double) as critical_1star_rate,
        avg(score::double) as avg_rating,
        min(reviewed_at) as first_seen_at,
        max(reviewed_at) as last_seen_at
    from base
    group by bank_id, display_name, segment, platform, app_version_minor
    having count(*) >= 25
)

select *
from agg
order by detractor_rate desc, review_count desc
