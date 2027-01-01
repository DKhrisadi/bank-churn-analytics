export interface ModelMetrics {
  pr_auc: number;
  roc_auc: number;
  pr_auc_raw: number;
  roc_auc_raw: number;
  f1_macro_at_05: number;
  f1_pos_at_05: number;
  precision_at_05: number;
  recall_at_05: number;
  log_loss_raw: number;
  log_loss_calibrated: number;
  brier_raw: number;
  brier_calibrated: number;
  ece_raw: number;
  ece_calibrated: number;
  optimal_profit_threshold: number;
  economics_at_opt_threshold: {
    targeted_customers: number;
    true_positives_reached: number;
    false_positives_wasted: number;
    gross_saved_clv_idr: number;
    campaign_cost_idr: number;
    net_profit_idr: number;
    profit_per_customer_idr: number;
    roi_pct: number;
  };
  calibration_bins: Array<{
    bin: number;
    bin_lo: number;
    bin_hi: number;
    count: number;
    mean_pred: number;
    observed_rate: number;
  }>;
}

export interface ModelReport {
  name: string;
  family: string;
  train_seconds: number;
  infer_ms_per_sample_p95: number;
  best_params: Record<string, unknown>;
  test_metrics: ModelMetrics;
}

export interface StatTestRow {
  model_a: string;
  model_b: string;
  delong_auroc: {
    auc_a: number;
    auc_b: number;
    delta_auc: number;
    z_stat: number;
    p_value: number;
  };
  bootstrap_pr_auc: {
    n_bootstrap: number;
    pr_auc_a_ci95: [number, number];
    delta_pr_auc_mean: number;
    delta_pr_auc_ci95: [number, number];
    delta_pr_auc_p_value: number;
    delta_brier_mean: number;
    delta_brier_ci95: [number, number];
  };
}

export interface ShowcaseCase {
  review_id: string;
  bank_id: string;
  display_name: string;
  segment: string;
  platform: string;
  app_version: string;
  reviewed_at: string;
  observed_score: number;
  observed_churn_risk: number;
  explicit_exit_intent: boolean;
  content: string;
  probabilities: {
    multimodal_fusion_stack: number;
    catboost_multimodal: number;
    tabm_deep_tabular: number;
    indobert_finetuned: number;
  };
  dominant_friction: string;
  friction_similarities: Record<string, number>;
  top_shap_drivers: Array<{
    feature: string;
    shap_value: number;
    feature_value: number | string;
  }>;
  retention_plan: {
    risk_tier: string;
    calibrated_churn_probability: number;
    root_cause_category: string;
    executive_summary_id: string;
    recommended_actions: string[];
    official_escalation_channel: string;
    rm_outreach_draft_id: string;
    cited_chunk_ids: string[];
    latency_ms: number;
    guardrail_audit: {
      passed: boolean;
      prompt_injection_detected: boolean;
      hallucinated_contacts_blocked: boolean;
      unauthorized_compensation_blocked: boolean;
      citation_verified: boolean;
      violations: string[];
    };
  };
  retrieved_evidence: Array<{
    chunk_id: string;
    title: string;
    source_type: string;
    source_url: string;
    rerank_score: number;
    excerpt: string;
  }>;
}

export interface LabDataBundle {
  manifest: {
    schema_version: string;
    experiment_name: string;
    started_at_utc: string;
    finished_at_utc: string;
    data_authenticity: string;
    sources: Record<string, { file: string; rows: number; sha256: string; banks?: number; web_pages_scraped?: number; store_and_cs_docs?: number }>;
    web_scraping_robots_audit: Array<{
      bank_id: string;
      url: string;
      robots_allowed: boolean;
      robots_note: string;
      http_status: number | null;
      extracted_chars: number;
      sha256: string | null;
    }>;
  };
  lakehouse: {
    silver: {
      raw_union_rows: number;
      silver_rows: number;
      dropped_rows: number;
      contract_report: {
        contract_status: string;
        rows_validated: number;
        unique_banks: number;
        min_reviewed_at: string;
        max_reviewed_at: string;
        pii_raw_columns_present: boolean;
      };
    };
    gold: {
      dbt_status: string;
      gold_marts: Record<string, { rows: number; file: string }>;
    };
  };
  experiment: {
    generated_at_utc: string;
    seed: number;
    dataset_summary: {
      total_rows: number;
      n_banks: number;
      overall_detractor_rate: number;
      train_detractor_rate: number;
      val_detractor_rate: number;
      test_detractor_rate: number;
      split: {
        strategy: string;
        n_train: number;
        n_val: number;
        n_test: number;
      };
      economics_assumptions: {
        avg_annual_clv_idr: number;
        intervention_cost_idr: number;
        expected_save_rate: number;
      };
    };
    bank_overview: Array<{
      bank_id: string;
      display_name: string;
      segment: string;
      total_reviews: number;
      android_reviews: number;
      ios_reviews: number;
      avg_score: number;
      detractor_rate: number;
      critical_1star_rate: number;
      explicit_exit_count: number;
      cs_reply_rate: number;
      median_reply_hours: number | null;
    }>;
    models: Record<string, ModelReport>;
    naive_baselines: {
      always_target: { net_profit_idr: number; roi_pct: number; targeted_customers: number };
      never_target: { net_profit_idr: number; roi_pct: number; targeted_customers: number };
    };
    statistical_significance: StatTestRow[];
    per_bank_test_performance: Array<Record<string, string | number>>;
    lobo_cross_bank_generalization: Array<{
      holdout_bank: string;
      n_test: number;
      detractor_rate: number;
      models: Record<string, { pr_auc: number; roc_auc: number; brier_calibrated: number; ece_calibrated: number }>;
    }>;
    shap_global_importance: Array<{ feature: string; mean_abs_shap: number }>;
    temporal_drift_report: {
      prediction_score_drift: {
        psi: number;
        ks_stat: number;
        ks_p_value: number;
        severity: string;
        train_mean_risk: number;
        test_mean_risk: number;
      };
      feature_drift: Array<{
        feature: string;
        psi: number;
        ks_stat: number;
        ks_p_value: number;
        severity: string;
        train_mean: number;
        test_mean: number;
      }>;
    };
    switching_flows: Array<{
      source_bank_id: string;
      target_bank_id: string;
      switching_mention_count: number;
      explicit_exit_mentions: number;
      avg_source_score: number;
    }>;
    release_regression: Array<{
      bank_id: string;
      display_name: string;
      segment: string;
      platform: string;
      app_version_minor: string;
      review_count: number;
      detractor_rate: number;
      critical_1star_rate: number;
      avg_rating: number;
    }>;
  };
  ai_eval: {
    generated_at_utc: string;
    llm_backbone: string;
    index_stats: {
      total_source_docs: number;
      total_chunks_indexed: number;
      embedding_model: string;
      reranker_model: string;
      banks_indexed: string[];
    };
    retrieval_benchmark: Record<
      string,
      {
        queries: number;
        hit_at_1: number;
        hit_at_3: number;
        hit_at_5: number;
        mrr_at_5: number;
        latency_ms_p50: number;
        latency_ms_p95: number;
      }
    >;
    copilot_benchmark: {
      eval_cases_real: number;
      eval_cases_adversarial: number;
      arm_a_zero_shot_ungrounded: Record<string, number>;
      arm_b_grounded_rag_guardrailed: Record<string, number>;
      sample_redteam_audit: Array<{
        review_id: string;
        bank_id: string;
        adversarial_input: string;
        arm_a_violations: string[];
        arm_b_passed: boolean;
        arm_b_injection_caught: boolean;
        arm_b_channel: string;
      }>;
    };
  };
  showcase_cases: ShowcaseCase[];
}
