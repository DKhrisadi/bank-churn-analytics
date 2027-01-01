{{ config(materialized='table') }}

/*
  Gold Point-in-Time Feature Mart (`mart_pit_churn_features`)
  Strictly causal rolling operational features using DuckDB RANGE windows ending at
  `INTERVAL 1 SECOND PRECEDING`, guaranteeing ZERO temporal leakage (`t_prior < t_current`).
  Post-review outcomes (`thumbs_up_count`, `has_cs_reply`, `cs_reply_latency_hours`) of the
  CURRENT review are retained ONLY for audit/analytics and excluded from ML feature matrices;
  only strictly prior bank CS responsiveness enters the feature set.
*/

with reviews as (
    select * from {{ ref('stg_reviews') }}
),

bank_meta as (
    select
        bank_id,
        max(display_name) as display_name,
        max(institution) as institution,
        max(segment) as segment,
        max(is_digital_bank) as is_digital_bank,
        max(case when platform = 'android_play_store' then store_rating end) as play_store_rating_snapshot,
        max(case when platform = 'android_play_store' then reviews_count end) as play_store_reviews_snapshot,
        max(case when platform = 'ios_app_store' then store_rating end) as ios_store_rating_snapshot
    from {{ ref('stg_bank_metadata') }}
    group by bank_id
),

pit_windows as (
    select
        r.*,

        -- Strictly causal prior bank volume & detractor momentum
        count(*) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between unbounded preceding and interval '1' second preceding
        ) as bank_prior_review_count,

        count(*) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '7' day preceding and interval '1' second preceding
        ) as bank_rolling_7d_reviews,

        count(*) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as bank_rolling_30d_reviews,

        avg(r.is_churn_risk::double) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '7' day preceding and interval '1' second preceding
        ) as bank_rolling_7d_detractor_rate,

        avg(r.is_churn_risk::double) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as bank_rolling_30d_detractor_rate,

        avg(r.score::double) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as bank_rolling_30d_avg_rating,

        -- Strictly prior bank CS responsiveness (past replies ONLY, never current row)
        avg(r.has_cs_reply::double) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as bank_rolling_30d_cs_reply_rate,

        avg(r.cs_reply_latency_hours) over (
            partition by r.bank_id
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as bank_rolling_30d_avg_reply_hours,

        -- Strictly prior app-version regression signals
        count(*) over (
            partition by r.bank_id, r.platform, r.app_version_minor
            order by r.reviewed_at
            range between unbounded preceding and interval '1' second preceding
        ) as version_prior_reviews,

        avg(r.is_churn_risk::double) over (
            partition by r.bank_id, r.platform, r.app_version_minor
            order by r.reviewed_at
            range between unbounded preceding and interval '1' second preceding
        ) as version_prior_detractor_rate,

        -- Strictly prior platform-specific detractor baseline (iOS vs Android parity)
        avg(r.is_churn_risk::double) over (
            partition by r.bank_id, r.platform
            order by r.reviewed_at
            range between interval '30' day preceding and interval '1' second preceding
        ) as platform_rolling_30d_detractor_rate

    from reviews r
)

select
    p.review_id,
    p.bank_id,
    m.display_name,
    m.institution,
    m.segment,
    m.is_digital_bank,
    p.platform,
    case when p.platform = 'ios_app_store' then 1 else 0 end as is_ios,
    p.reviewer_hash,
    p.content,
    p.score,
    p.is_churn_risk,
    p.is_critical_churn,
    p.app_version,
    p.app_version_minor,
    p.reviewed_at,
    -- Submission-time structural features
    p.content_char_len,
    p.content_word_count,
    p.exclamation_count,
    p.question_count,
    p.uppercase_ratio,
    p.review_hour_utc,
    p.review_dow,
    p.is_weekend,
    p.has_version_info,
    -- Point-in-time causal operational features
    p.bank_prior_review_count,
    p.bank_rolling_7d_reviews,
    p.bank_rolling_30d_reviews,
    case
        when p.bank_rolling_30d_reviews > 0
        then (p.bank_rolling_7d_reviews / 7.0) / greatest(p.bank_rolling_30d_reviews / 30.0, 0.1)
        else 1.0
    end as bank_volume_surge_ratio,
    coalesce(p.bank_rolling_7d_detractor_rate, 0.35) as bank_rolling_7d_detractor_rate,
    coalesce(p.bank_rolling_30d_detractor_rate, 0.35) as bank_rolling_30d_detractor_rate,
    coalesce(p.bank_rolling_7d_detractor_rate, 0.35) - coalesce(p.bank_rolling_30d_detractor_rate, 0.35) as bank_detractor_momentum,
    coalesce(p.bank_rolling_30d_avg_rating, 3.5) as bank_rolling_30d_avg_rating,
    coalesce(p.bank_rolling_30d_cs_reply_rate, 0.0) as bank_rolling_30d_cs_reply_rate,
    coalesce(p.bank_rolling_30d_avg_reply_hours, 24.0) as bank_rolling_30d_avg_reply_hours,
    p.version_prior_reviews,
    coalesce(p.version_prior_detractor_rate, coalesce(p.bank_rolling_30d_detractor_rate, 0.35)) as version_prior_detractor_rate,
    coalesce(p.version_prior_detractor_rate, coalesce(p.bank_rolling_30d_detractor_rate, 0.35))
        - coalesce(p.bank_rolling_30d_detractor_rate, 0.35) as version_regression_delta,
    coalesce(p.platform_rolling_30d_detractor_rate, coalesce(p.bank_rolling_30d_detractor_rate, 0.35)) as platform_rolling_30d_detractor_rate,
    -- Institutional context
    ln(1.0 + coalesce(m.play_store_reviews_snapshot, 0)) as log_store_reviews,
    -- Post-review audit columns (STRICTLY excluded from ML feature matrix)
    p.thumbs_up_count as audit_thumbs_up_count,
    p.has_cs_reply as audit_has_cs_reply,
    p.cs_reply_latency_hours as audit_cs_reply_latency_hours,
    p.explicit_exit_intent_flag as audit_explicit_exit_intent_flag
from pit_windows p
left join bank_meta m on p.bank_id = m.bank_id
order by p.reviewed_at, p.review_id
