{{ config(materialized='table') }}

/*
  Gold Mart: Directed Indonesian Bank Switching Flows (`mart_bank_switching_flows`)
  Detects explicit competitor bank mentions inside detractor/churn-risk customer reviews
  to quantify real cross-bank switching pressure (Source Bank -> Mentioned Competitor Bank).
*/

with detractors as (
    select
        review_id,
        bank_id as source_bank_id,
        platform,
        score,
        reviewed_at,
        content,
        content_lower,
        explicit_exit_intent_flag
    from {{ ref('stg_reviews') }}
    where is_churn_risk = 1
),

aliases as (
    select target_bank_id, alias
    from {{ source('raw_lakehouse', 'bank_aliases') }}
    where length(alias) >= 3
),

matched as (
    select distinct
        d.review_id,
        d.source_bank_id,
        a.target_bank_id,
        d.score,
        d.explicit_exit_intent_flag,
        d.reviewed_at
    from detractors d
    join aliases a
      on a.target_bank_id != d.source_bank_id
     and regexp_matches(d.content_lower, '\b' || a.alias || '\b')
)

select
    source_bank_id,
    target_bank_id,
    count(*) as switching_mention_count,
    sum(explicit_exit_intent_flag) as explicit_exit_mentions,
    avg(score::double) as avg_source_score,
    min(reviewed_at) as first_observed_at,
    max(reviewed_at) as last_observed_at
from matched
group by source_bank_id, target_bank_id
order by switching_mention_count desc
