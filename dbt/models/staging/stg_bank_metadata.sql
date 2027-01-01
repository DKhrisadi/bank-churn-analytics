{{ config(materialized='view') }}

with ranked as (
    select
        bank_id,
        display_name,
        institution,
        ticker,
        segment,
        case when segment = 'digital_bank' then 1 else 0 end as is_digital_bank,
        platform,
        store_app_id,
        store_rating,
        ratings_count,
        reviews_count,
        real_installs,
        current_version,
        developer,
        developer_email,
        developer_website,
        scraped_at_utc
    from {{ source('raw_lakehouse', 'silver_bank_metadata') }}
)

select * from ranked
