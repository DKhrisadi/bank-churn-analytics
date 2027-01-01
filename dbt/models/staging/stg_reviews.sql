{{ config(materialized='view') }}

with base as (
    select
        review_id,
        bank_id,
        platform,
        store_app_id,
        reviewer_hash,
        content,
        lower(content) as content_lower,
        score,
        -- Primary supervised target: NPS Detractor / High Attrition Risk (1-2 stars vs 3-5 stars)
        case when score <= 2 then 1 else 0 end as is_churn_risk,
        case when score = 1 then 1 else 0 end as is_critical_churn,
        thumbs_up_count,
        coalesce(nullif(trim(app_version), ''), 'unknown') as app_version,
        case
            when app_version is not null and regexp_matches(trim(app_version), '^[0-9]+\.[0-9]+')
            then regexp_extract(trim(app_version), '^([0-9]+\.[0-9]+)', 1)
            else 'unknown'
        end as app_version_minor,
        reviewed_at,
        reply_content,
        replied_at,
        case when reply_content is not null and length(trim(reply_content)) > 0 then 1 else 0 end as has_cs_reply,
        case
            when replied_at is not null and replied_at >= reviewed_at
            then least(epoch(replied_at - reviewed_at) / 3600.0, 720.0)
            else null
        end as cs_reply_latency_hours,
        -- Purely pre-post / submission-time structural text features
        length(content) as content_char_len,
        array_length(string_split(trim(content), ' ')) as content_word_count,
        length(content) - length(replace(content, '!', '')) as exclamation_count,
        length(content) - length(replace(content, '?', '')) as question_count,
        case
            when length(regexp_replace(content, '[^A-Za-z]', '', 'g')) > 0
            then length(regexp_replace(content, '[^A-Z]', '', 'g')) * 1.0
                 / length(regexp_replace(content, '[^A-Za-z]', '', 'g'))
            else 0.0
        end as uppercase_ratio,
        extract(hour from reviewed_at) as review_hour_utc,
        extract(dow from reviewed_at) as review_dow,
        case when extract(dow from reviewed_at) in (0, 6) then 1 else 0 end as is_weekend,
        case when app_version is not null and length(trim(app_version)) > 0 then 1 else 0 end as has_version_info,
        -- Analytics-only explicit exit/switching intent flag (NEVER used as supervised ML input feature)
        case
            when regexp_matches(
                lower(content),
                '(tutup rekening|hapus akun|uninstal|uninstall|pindah bank|pindah ke|ganti bank|cabut|beralih ke|jangan jadi nasabah|kapok pakai|mending pindah)'
            ) then 1
            else 0
        end as explicit_exit_intent_flag,
        scraped_at_utc
    from {{ source('raw_lakehouse', 'silver_reviews') }}
)

select * from base
