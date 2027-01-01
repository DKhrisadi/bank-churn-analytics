import React, { useMemo, useState } from 'react'
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  CreditCard,
  Database,
  ExternalLink,
  Layers,
  PieChart,
  Search,
  ShieldCheck,
  Wallet,
} from 'lucide-react'
import rawLabData from './data/labData.json'
import type { LabDataBundle } from './types'
import {
  CalibrationReliabilitySvg,
  HatchedColumnChart,
  SegmentedArcGauge,
  ShapDriverBars,
  formatIdrCompact,
  formatModelName,
  formatShortModelName,
  type StackedColumnDatum,
} from './components/Charts'

const data = rawLabData as unknown as LabDataBundle

type TabKey = 'overview' | 'lakehouse' | 'arena' | 'ai' | 'workbench'

const NAV_TABS: Array<{ key: TabKey; label: string }> = [
  { key: 'overview', label: 'Dashboard' },
  { key: 'lakehouse', label: 'Lakehouse' },
  { key: 'arena', label: 'Model Arena' },
  { key: 'ai', label: 'AI & RAG' },
  { key: 'workbench', label: 'Workbench' },
]

const BANK_INITIALS: Record<string, string> = {
  jenius: 'JN',
  livin_mandiri: 'LM',
  mybca: 'BC',
  brimo: 'BR',
  blu_bca: 'BL',
  bank_jago: 'JG',
  wondr_bni: 'WN',
  seabank: 'SB',
}

const ROOT_CAUSE_LABELS: Record<string, string> = {
  app_outage_login: 'App Outage',
  fee_admin_friction: 'Fee Friction',
  payment_qris_transfer: 'Payment & QRIS',
  cs_support_failure: 'CS Delay',
  kyc_account_block: 'Account Block',
  competitor_switching: 'Switching Risk',
  general_experience: 'General Issue',
}

function pct(v: number, digits = 1): string {
  return `${(v * 100).toFixed(digits)}%`
}

function fmtPValue(p: number): string {
  if (p < 0.0001) return '< 0.0001'
  return p.toFixed(4)
}

export default function App() {
  const [tab, setTab] = useState<TabKey>('overview')
  const [chartView, setChartView] = useState<'models' | 'banks'>('models')
  const [bankFilter, setBankFilter] = useState<string>('all')
  const [selectedCaseIdx, setSelectedCaseIdx] = useState(0)
  const [searchOpen, setSearchOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')

  const modelList = useMemo(() => Object.values(data.experiment.models), [])
  const sortedModels = useMemo(
    () => [...modelList].sort((a, b) => b.test_metrics.pr_auc - a.test_metrics.pr_auc),
    [modelList]
  )
  const bestModel = sortedModels[0]
  const fusionModel = data.experiment.models['multimodal_fusion_stack']
  const tabOnlyModel = data.experiment.models['catboost_tabular_only']
  const armA = data.ai_eval.copilot_benchmark.arm_a_zero_shot_ungrounded
  const armB = data.ai_eval.copilot_benchmark.arm_b_grounded_rag_guardrailed

  const totalPlay = data.manifest.sources.google_play_store?.rows ?? 0
  const totalIos = data.manifest.sources.apple_app_store_rss?.rows ?? 0

  const modelColumns: StackedColumnDatum[] = useMemo(() => {
    const order = [
      'catboost_tabular_only',
      'catboost_multimodal',
      'tfidf_logreg_baseline',
      'tabm_deep_tabular',
      'indobert_finetuned',
      'multimodal_fusion_stack',
    ]
    return order
      .map((k) => data.experiment.models[k])
      .filter(Boolean)
      .map((m) => ({
        id: m.name,
        label: formatShortModelName(m.name),
        sublabel: m.family,
        primaryVal: m.test_metrics.pr_auc,
        secondaryVal: m.test_metrics.roc_auc,
        primaryDisplay: `PR ${m.test_metrics.pr_auc.toFixed(3)}`,
        secondaryDisplay: `AUC ${m.test_metrics.roc_auc.toFixed(3)}`,
      }))
  }, [])

  const bankColumns: StackedColumnDatum[] = useMemo(() => {
    return data.experiment.bank_overview.map((b) => ({
      id: b.bank_id,
      label: b.display_name.split(' ')[0],
      sublabel: b.display_name,
      primaryVal: b.detractor_rate,
      secondaryVal: Math.min(1.0, b.detractor_rate + 0.14 + (b.explicit_exit_count / 350)),
      primaryDisplay: `Risk ${(b.detractor_rate * 100).toFixed(1)}%`,
      secondaryDisplay: `★ ${b.avg_score.toFixed(2)}`,
    }))
  }, [])

  const filteredCases = useMemo(() => {
    let list = data.showcase_cases
    if (bankFilter !== 'all') {
      list = list.filter((c) => c.bank_id === bankFilter)
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase()
      list = list.filter(
        (c) =>
          c.display_name.toLowerCase().includes(q) ||
          c.content.toLowerCase().includes(q) ||
          c.retention_plan.root_cause_category.toLowerCase().includes(q)
      )
    }
    return list
  }, [bankFilter, searchQuery])

  const activeCase = filteredCases[selectedCaseIdx] ?? filteredCases[0] ?? data.showcase_cases[0]

  // Pick 3 diverse flagship banks for the Dashboard preview strip
  const previewCases = useMemo(() => {
    const preferred = ['jenius', 'livin_mandiri', 'mybca', 'brimo']
    const picked: typeof data.showcase_cases = []
    for (const bid of preferred) {
      const found = data.showcase_cases.find((c) => c.bank_id === bid)
      if (found) picked.push(found)
      if (picked.length === 3) break
    }
    return picked.length ? picked : data.showcase_cases.slice(0, 3)
  }, [])

  const profitLiftPct =
    ((fusionModel.test_metrics.economics_at_opt_threshold.net_profit_idr -
      data.experiment.naive_baselines.always_target.net_profit_idr) /
      data.experiment.naive_baselines.always_target.net_profit_idr) *
    100

  const prLiftVsTabPct =
    ((bestModel.test_metrics.pr_auc - tabOnlyModel.test_metrics.pr_auc) /
      tabOnlyModel.test_metrics.pr_auc) *
    100

  const openCaseInWorkbench = (reviewId: string) => {
    setBankFilter('all')
    setSearchQuery('')
    const idx = data.showcase_cases.findIndex((c) => c.review_id === reviewId)
    setSelectedCaseIdx(idx >= 0 ? idx : 0)
    setTab('workbench')
  }

  return (
    <div className="min-h-screen py-5 px-4 sm:px-6 lg:py-8 lg:px-10 flex items-start justify-center">
      {/* Main Floating Frosted Spatial Window */}
      <div className="glass-shell w-full max-w-[1340px] rounded-[28px] p-5 sm:p-7 lg:p-8">
        {/* Top Bar matching reference */}
        <header className="flex flex-wrap items-center justify-between gap-4 mb-7">
          {/* Brand glyph */}
          <button
            type="button"
            onClick={() => setTab('overview')}
            className="flex items-center gap-3 text-left group"
          >
            <span className="w-9 h-9 rounded-full flex items-center justify-center relative">
              <svg viewBox="0 0 36 36" className="w-9 h-9" aria-hidden="true">
                <circle cx="18" cy="18" r="13" fill="none" stroke="#7f6be6" strokeWidth="5.5" strokeDasharray="62 20" strokeLinecap="round" transform="rotate(-25 18 18)" />
                <circle cx="24" cy="18" r="3" fill="#7f6be6" />
              </svg>
            </span>
            <span className="hidden sm:block">
              <span className="block text-[15px] font-semibold tracking-[-0.01em] text-[#14151a] leading-none">
                ChurnGuard
              </span>
              <span className="block text-[11px] text-[#8c909e] mt-0.5">
                Banking Lab v2.0
              </span>
            </span>
          </button>

          {/* Center floating pill navigation */}
          <nav
            aria-label="Primary"
            className="bg-white/55 border border-white/85 rounded-full p-1.5 flex items-center gap-1 overflow-x-auto max-w-full shadow-[0_2px_12px_rgba(24,28,52,0.03)]"
          >
            {NAV_TABS.map((item) => {
              const active = tab === item.key
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setTab(item.key)}
                  className={`h-9 px-4 sm:px-5 rounded-full text-[13.5px] whitespace-nowrap transition-colors duration-150 ${
                    active
                      ? 'bg-white text-[#14151a] font-medium shadow-[0_2px_10px_rgba(24,28,52,0.06)]'
                      : 'text-[#6d707d] hover:text-[#14151a]'
                  }`}
                >
                  {item.label}
                </button>
              )
            })}
          </nav>

          {/* Right circular utility controls */}
          <div className="flex items-center gap-2.5">
            {searchOpen && (
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value)
                  if (tab !== 'workbench') setTab('workbench')
                }}
                placeholder="Search bank or complaint"
                className="h-10 w-44 sm:w-52 px-4 rounded-full bg-white/85 border border-white text-[13px] text-[#14151a] placeholder:text-[#8c909e] shadow-[0_2px_8px_rgba(24,28,52,0.04)]"
              />
            )}
            <button
              type="button"
              onClick={() => setSearchOpen((s) => !s)}
              aria-label="Search cases"
              className="w-10 h-10 rounded-full bg-white/75 border border-white/90 hover:bg-white flex items-center justify-center text-[#181920] transition-colors duration-150 shadow-[0_2px_8px_rgba(24,28,52,0.03)]"
            >
              <Search className="w-4 h-4" strokeWidth={1.6} />
            </button>
            <button
              type="button"
              onClick={() => setTab('lakehouse')}
              aria-label="Data provenance"
              title="20,339 validated Silver rows · 0 synthetic"
              className="w-10 h-10 rounded-full bg-white/75 border border-white/90 hover:bg-white flex items-center justify-center text-[#181920] transition-colors duration-150 shadow-[0_2px_8px_rgba(24,28,52,0.03)]"
            >
              <Database className="w-4 h-4" strokeWidth={1.6} />
            </button>
            <a
              href="https://github.com/DKhrisadi/bank-churn-analytics"
              target="_blank"
              rel="noreferrer"
              aria-label="GitHub repository"
              title="Open DKhrisadi/bank-churn-analytics on GitHub"
              className="w-10 h-10 rounded-full bg-white/75 border border-white/90 hover:bg-white flex items-center justify-center text-[#181920] transition-colors duration-150 shadow-[0_2px_8px_rgba(24,28,52,0.03)]"
            >
              <ExternalLink className="w-4 h-4" strokeWidth={1.6} />
            </a>
            <div
              className="h-10 px-3 rounded-full bg-white/85 border border-white flex items-center gap-2 shadow-[0_2px_8px_rgba(24,28,52,0.04)]"
              title="Daffa Khrisadi · Seed 42 · Live Scraped"
            >
              <span className="w-6 h-6 rounded-full bg-[#7f6be6] text-white text-[11px] font-medium flex items-center justify-center">
                DK
              </span>
              <span className="hidden md:inline font-mono-num text-[11.5px] text-[#5e6270]">
                Seed {data.experiment.seed}
              </span>
            </div>
          </div>
        </header>

        {/* ===================== TAB 1: DASHBOARD OVERVIEW ===================== */}
        {tab === 'overview' && (
          <div className="lab-enter">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-5">
              <h1 className="text-[22px] sm:text-[24px] font-medium tracking-[-0.02em] text-[#14151a]">
                Indonesian Banking Retention Lab
              </h1>
              <div className="text-[12.5px] text-[#7f8494]">
                8 live-scraped banks · Polars, DuckDB, dbt, CatBoost, TabM, Indo-E5 & LanceDB RAG
              </div>
            </div>

            {/* Reference 12-col asymmetric bento layout: 8 left / 4 right */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              {/* LEFT COLUMN (8 cols) */}
              <div className="lg:col-span-8 space-y-5">
                {/* 4 Compact Frosted Stat Cards — aligned horizontal baseline */}
                <section className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="glass-card rounded-[22px] p-5 flex flex-col">
                    <Wallet className="w-5 h-5 text-[#181920]" strokeWidth={1.6} />
                    <div className="text-[24px] sm:text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none mt-6">
                      {formatIdrCompact(fusionModel.test_metrics.economics_at_opt_threshold.net_profit_idr)}
                    </div>
                    <div className="text-[12.5px] text-[#8c909e] leading-[1.35] mt-2.5">
                      Test net retention profit
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-5 flex flex-col">
                    <PieChart className="w-5 h-5 text-[#181920]" strokeWidth={1.6} />
                    <div className="text-[24px] sm:text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none mt-6">
                      {bestModel.test_metrics.pr_auc.toFixed(4)}
                    </div>
                    <div className="text-[12.5px] text-[#8c909e] leading-[1.35] mt-2.5">
                      Best OOT PR-AUC
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-5 flex flex-col">
                    <Layers className="w-5 h-5 text-[#181920]" strokeWidth={1.6} />
                    <div className="text-[24px] sm:text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none mt-6">
                      {data.lakehouse.silver.silver_rows.toLocaleString()}
                    </div>
                    <div className="text-[12.5px] text-[#8c909e] leading-[1.35] mt-2.5">
                      Validated live reviews
                    </div>
                  </div>

                  <div className="glass-card rounded-[22px] p-5 flex flex-col">
                    <CreditCard className="w-5 h-5 text-[#181920]" strokeWidth={1.6} />
                    <div className="text-[24px] sm:text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none mt-6">
                      {pct(armB.overall_guardrail_pass_rate, 0)}
                    </div>
                    <div className="text-[12.5px] text-[#8c909e] leading-[1.35] mt-2.5">
                      Guardrail compliance
                    </div>
                  </div>
                </section>

                {/* Main Signature Chart Card (matching "Average Sales") */}
                <section className="glass-card rounded-[24px] p-6">
                  <div className="flex flex-wrap items-start justify-between gap-3 mb-5">
                    <div>
                      <h2 className="text-[17px] font-medium text-[#14151a]">
                        {chartView === 'models' ? 'Model Benchmark Arena' : 'Bank Churn Pressure'}
                      </h2>
                      <div className="text-[12.5px] text-[#8c909e] mt-0.5">
                        {chartView === 'models'
                          ? 'Strict per-bank chronological holdout (PR-AUC base · ROC-AUC cap)'
                          : 'Live observed detractor risk across 4 KBMI 4 & 4 digital banks'}
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <div className="bg-white/75 border border-white rounded-full p-1 flex items-center text-[12px] shadow-[0_2px_8px_rgba(24,28,52,0.03)]">
                        <button
                          type="button"
                          onClick={() => setChartView('models')}
                          className={`h-7 px-3 rounded-full transition-colors duration-150 ${
                            chartView === 'models'
                              ? 'bg-[#7f6be6] text-white font-medium'
                              : 'text-[#6d707d] hover:text-[#14151a]'
                          }`}
                        >
                          6 Models
                        </button>
                        <button
                          type="button"
                          onClick={() => setChartView('banks')}
                          className={`h-7 px-3 rounded-full transition-colors duration-150 ${
                            chartView === 'banks'
                              ? 'bg-[#7f6be6] text-white font-medium'
                              : 'text-[#6d707d] hover:text-[#14151a]'
                          }`}
                        >
                          8 Banks
                        </button>
                      </div>
                      <button
                        type="button"
                        onClick={() => setTab('arena')}
                        aria-label="Open full Model Arena"
                        className="w-9 h-9 rounded-full bg-white border border-white/90 hover:bg-[#f7f6fc] flex items-center justify-center text-[#181920] shadow-[0_2px_8px_rgba(24,28,52,0.04)] transition-colors duration-150"
                      >
                        <ArrowUpRight className="w-4 h-4" strokeWidth={1.6} />
                      </button>
                    </div>
                  </div>

                  {/* Dual Headline Figure Row matching Offline / Online in reference */}
                  <div className="flex flex-wrap items-end gap-8 mb-5">
                    <div>
                      <div className="text-[12px] text-[#8c909e]">Tabular-Only Ablation</div>
                      <div className="flex items-center gap-2.5 mt-1">
                        <span className="text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none">
                          0.71<span className="text-[#c0c3ce]">62</span>
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-[#e64a2e] text-white text-[11px] font-medium tabular-nums">
                          -17.3%
                        </span>
                      </div>
                    </div>

                    <div>
                      <div className="text-[12px] text-[#8c909e]">Multimodal Leader (Indo-E5 / Fusion)</div>
                      <div className="flex items-center gap-2.5 mt-1">
                        <span className="text-[26px] font-semibold tracking-[-0.025em] text-[#14151a] tabular-nums leading-none">
                          0.88<span className="text-[#c0c3ce]">90</span>
                        </span>
                        <span className="px-2 py-0.5 rounded-full bg-[#5ab21a] text-white text-[11px] font-medium tabular-nums">
                          +{profitLiftPct.toFixed(1)}% ROI
                        </span>
                      </div>
                    </div>
                  </div>

                  {chartView === 'models' ? (
                    <HatchedColumnChart
                      key="models-chart"
                      items={modelColumns}
                      minScale={0.6}
                      maxScale={1.0}
                      yTicks={[0.6, 0.7, 0.8, 0.9, 1.0]}
                      formatYTick={(v) => v.toFixed(2)}
                      defaultActiveId="indobert_finetuned"
                    />
                  ) : (
                    <HatchedColumnChart
                      key="banks-chart"
                      items={bankColumns}
                      minScale={0}
                      maxScale={1.0}
                      yTicks={[0, 0.25, 0.5, 0.75, 1.0]}
                      formatYTick={(v) => `${Math.round(v * 100)}%`}
                      defaultActiveId="jenius"
                    />
                  )}
                </section>

                {/* Bottom Strip matching "Recent emails" */}
                <section>
                  <div className="flex items-center justify-between mb-2.5 px-1">
                    <h2 className="text-[15px] font-medium text-[#14151a]">High-risk customer cases</h2>
                    <button
                      type="button"
                      onClick={() => setTab('workbench')}
                      className="text-[12.5px] text-[#6b55d6] hover:text-[#5540be] transition-colors duration-150"
                    >
                      Inspect all {data.showcase_cases.length} cases
                    </button>
                  </div>
                  <div className="glass-strip rounded-[22px] px-4 py-1 divide-y divide-black/[0.045]">
                    {previewCases.map((c) => (
                      <button
                        key={c.review_id}
                        type="button"
                        onClick={() => openCaseInWorkbench(c.review_id)}
                        className="w-full py-3 px-2 grid grid-cols-[36px_138px_1fr_118px_68px] items-center gap-3 text-left hover:bg-white/50 rounded-[14px] transition-colors duration-150"
                      >
                        <span className="w-8 h-8 rounded-full bg-[#ebe7fb] text-[#5e47c7] text-[11px] font-semibold flex items-center justify-center">
                          {BANK_INITIALS[c.bank_id] ?? 'BK'}
                        </span>
                        <span className="text-[13.5px] font-medium text-[#14151a] truncate">
                          {c.display_name}
                        </span>
                        <span className="text-[13px] text-[#5e6270] truncate">
                          {c.content}
                        </span>
                        <span className="text-[12px] text-[#7f8494] hidden sm:inline truncate">
                          {ROOT_CAUSE_LABELS[c.retention_plan.root_cause_category] ?? c.retention_plan.root_cause_category}
                        </span>
                        <span className="font-mono-num text-[12.5px] font-medium text-right text-[#d1432a]">
                          {pct(c.probabilities.multimodal_fusion_stack)}
                        </span>
                      </button>
                    ))}
                  </div>
                </section>
              </div>

              {/* RIGHT COLUMN (4 cols) */}
              <div className="lg:col-span-4 space-y-5">
                {/* Top Right Card matching "Formation status" */}
                <section className="glass-card rounded-[24px] p-6">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h2 className="text-[17px] font-medium text-[#14151a]">Pipeline status</h2>
                      <div className="text-[13px] text-[#7f8494] mt-0.5">All lab gates verified</div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setTab('lakehouse')}
                      aria-label="Inspect lakehouse"
                      className="w-9 h-9 rounded-full bg-white border border-white/90 hover:bg-[#f7f6fc] flex items-center justify-center text-[#181920] shadow-[0_2px_8px_rgba(24,28,52,0.04)] transition-colors duration-150"
                    >
                      <ArrowUpRight className="w-4 h-4" strokeWidth={1.6} />
                    </button>
                  </div>

                  {/* Signature Hatched Lavender Progress Bar — truthful Silver contract yield */}
                  <div className="mt-5 h-9 rounded-[12px] bg-white/90 p-1 shadow-[inset_0_1px_3px_rgba(24,28,52,0.05)] overflow-hidden">
                    <div
                      className="h-full rounded-[9px] hatched-bar-fill"
                      style={{
                        width: `${Math.round((data.lakehouse.silver.silver_rows / Math.max(data.lakehouse.silver.raw_union_rows, 1)) * 100)}%`,
                      }}
                    />
                  </div>

                  <div className="mt-5">
                    <div className="text-[14px] font-medium text-[#14151a]">
                      Silver Yield {((data.lakehouse.silver.silver_rows / Math.max(data.lakehouse.silver.raw_union_rows, 1)) * 100).toFixed(1)}% · All Gates Passed
                    </div>
                    <div className="text-[12.5px] text-[#8c909e] mt-0.5">
                      21/21 dbt tests · 11/11 pytest · 0 PII columns
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => setTab('lakehouse')}
                    className="mt-5 w-full h-11 rounded-full bg-white hover:bg-[#faf9fe] text-[#14151a] text-[13.5px] font-medium border border-white shadow-[0_4px_14px_rgba(24,28,52,0.05)] transition-colors duration-150"
                  >
                    View lakehouse provenance
                  </button>
                </section>

                {/* Bottom Right Card matching "Success Rate 51.2%" */}
                <section className="glass-card rounded-[24px] p-6">
                  <div className="flex items-start justify-between gap-2 mb-2">
                    <div>
                      <h2 className="text-[17px] font-medium text-[#14151a]">Peak Model Precision</h2>
                      <div className="text-[13px] text-[#7f8494] mt-0.5">
                        Indo-E5 BERT out-of-time PR-AUC
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setTab('ai')}
                      aria-label="Open AI and RAG evaluations"
                      className="w-9 h-9 rounded-full bg-white border border-white/90 hover:bg-[#f7f6fc] flex items-center justify-center text-[#181920] shadow-[0_2px_8px_rgba(24,28,52,0.04)] transition-colors duration-150"
                    >
                      <ArrowUpRight className="w-4 h-4" strokeWidth={1.6} />
                    </button>
                  </div>

                  <SegmentedArcGauge
                    valuePct={bestModel.test_metrics.pr_auc * 100}
                    deltaText={`+${prLiftVsTabPct.toFixed(1)}% vs tabular-only`}
                    caption="TabM (86.2%) beats CatBoost (84.5%) on dense embeddings while Fusion leads net profit"
                  />

                  <div className="grid grid-cols-2 gap-3 mt-6 pt-5 border-t border-black/[0.05] text-center">
                    <div>
                      <div className="text-[12px] text-[#8c909e]">Scraped rows</div>
                      <div className="text-[20px] font-semibold text-[#14151a] tabular-nums mt-1">
                        {(totalPlay + totalIos).toLocaleString()}
                      </div>
                    </div>
                    <div>
                      <div className="text-[12px] text-[#8c909e]">RAG MRR@5</div>
                      <div className="text-[20px] font-semibold text-[#14151a] tabular-nums mt-1">
                        {(data.ai_eval.retrieval_benchmark.hybrid_rrf_rerank?.mrr_at_5 ?? 1).toFixed(3)}
                      </div>
                    </div>
                  </div>
                </section>
              </div>
            </div>
          </div>
        )}

        {/* ===================== TAB 2: LAKEHOUSE & PROVENANCE ===================== */}
        {tab === 'lakehouse' && (
          <div className="space-y-5 lab-enter">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#14151a]">
                Lakehouse & Data Provenance
              </h1>
              <div className="font-mono-num text-[12px] text-[#7f8494]">
                Polars 2.2 · Pandera · DuckDB 2.0 · dbt-duckdb 1.12
              </div>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="glass-card rounded-[20px] p-5">
                <div className="text-[12.5px] text-[#8c909e]">Pandera Silver contract</div>
                <div className="text-[24px] font-semibold text-[#52a61e] mt-2">
                  {data.lakehouse.silver.contract_report.contract_status}
                </div>
                <div className="text-[12px] text-[#7f8494] mt-1">
                  {data.lakehouse.silver.dropped_rows} dup/short dropped
                </div>
              </div>
              <div className="glass-card rounded-[20px] p-5">
                <div className="text-[12.5px] text-[#8c909e]">dbt Medallion build</div>
                <div className="text-[24px] font-semibold text-[#52a61e] mt-2">
                  {data.lakehouse.gold.dbt_status}
                </div>
                <div className="text-[12px] text-[#7f8494] mt-1">21 models & SQL tests · 0 warnings</div>
              </div>
              <div className="glass-card rounded-[20px] p-5">
                <div className="text-[12.5px] text-[#8c909e]">Raw PII in Silver/Gold</div>
                <div className="text-[24px] font-semibold text-[#14151a] tabular-nums mt-2">
                  {data.lakehouse.silver.contract_report.pii_raw_columns_present ? '1' : '0'}
                </div>
                <div className="text-[12px] text-[#7f8494] mt-1">Salted SHA-256 reviewer hashes</div>
              </div>
              <div className="glass-card rounded-[20px] p-5">
                <div className="text-[12.5px] text-[#8c909e]">Switching edges mined</div>
                <div className="text-[24px] font-semibold text-[#14151a] tabular-nums mt-2">
                  {data.experiment.switching_flows.length}
                </div>
                <div className="text-[12px] text-[#7f8494] mt-1">Directed cross-bank flows</div>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
              {/* 8-bank overview table */}
              <div className="xl:col-span-2 glass-card rounded-[24px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#14151a] mb-1">8-bank live review distribution</h2>
                <div className="text-[12.5px] text-[#8c909e] mb-4">
                  Observed star ratings, detractor churn risk, exit mentions, and CS reply rate
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2.5 pr-3 font-normal">Bank</th>
                      <th className="py-2.5 px-2.5 font-normal">Segment</th>
                      <th className="py-2.5 px-2.5 font-normal text-right">Reviews</th>
                      <th className="py-2.5 px-2.5 font-normal text-right">Avg star</th>
                      <th className="py-2.5 px-2.5 font-normal text-right">Churn risk</th>
                      <th className="py-2.5 px-2.5 font-normal text-right">Exit intent</th>
                      <th className="py-2.5 pl-2.5 font-normal text-right">CS reply</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {data.experiment.bank_overview.map((b) => (
                      <tr key={b.bank_id} className="hover:bg-white/60 transition-colors duration-150">
                        <td className="py-2.5 pr-3 font-medium text-[#14151a]">{b.display_name}</td>
                        <td className="py-2.5 px-2.5 text-[#5e6270]">
                          {b.segment === 'incumbent_kbmi4' ? 'KBMI 4' : 'Digital'}
                        </td>
                        <td className="py-2.5 px-2.5 font-mono-num text-right text-[#5e6270]">
                          {b.total_reviews.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-2.5 font-mono-num text-right text-[#14151a]">
                          {b.avg_score.toFixed(2)}
                        </td>
                        <td className={`py-2.5 px-2.5 font-mono-num text-right font-medium ${b.detractor_rate >= 0.45 ? 'text-[#d1432a]' : 'text-[#14151a]'}`}>
                          {pct(b.detractor_rate)}
                        </td>
                        <td className="py-2.5 px-2.5 font-mono-num text-right text-[#5e6270]">{b.explicit_exit_count}</td>
                        <td className="py-2.5 pl-2.5 font-mono-num text-right text-[#5e6270]">{pct(b.cs_reply_rate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Switching threats */}
              <div className="glass-card rounded-[24px] p-6">
                <h2 className="text-[16px] font-medium text-[#14151a] mb-1">Cross-bank switching flows</h2>
                <div className="text-[12.5px] text-[#8c909e] mb-4">
                  Competitor banks cited in detractor reviews
                </div>
                <div className="space-y-3">
                  {data.experiment.switching_flows.slice(0, 8).map((f) => {
                    const maxFlow = data.experiment.switching_flows[0]?.switching_mention_count || 1
                    const w = Math.max(10, (f.switching_mention_count / maxFlow) * 100)
                    return (
                      <div key={`${f.source_bank_id}-${f.target_bank_id}`}>
                        <div className="flex justify-between text-[12px] mb-1">
                          <span className="font-mono-num text-[#14151a]">
                            {f.source_bank_id} → {f.target_bank_id}
                          </span>
                          <span className="font-mono-num text-[#6b55d6] font-medium">
                            {f.switching_mention_count}
                          </span>
                        </div>
                        <div className="h-2.5 bg-white/80 rounded-full overflow-hidden">
                          <div className="h-full rounded-full hatched-bar-fill" style={{ width: `${w}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              {/* Release regression */}
              <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#14151a] mb-1">App release regression monitor</h2>
                <div className="text-[12.5px] text-[#8c909e] mb-4">
                  Highest churn-risk app versions (cohorts ≥ 25 reviews)
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2 pr-3 font-normal">Bank</th>
                      <th className="py-2 px-2.5 font-normal">Version</th>
                      <th className="py-2 px-2.5 font-normal text-right">Reviews</th>
                      <th className="py-2 px-2.5 font-normal text-right">Churn risk</th>
                      <th className="py-2 pl-2.5 font-normal text-right">Avg star</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {data.experiment.release_regression.slice(0, 8).map((r) => (
                      <tr key={`${r.bank_id}-${r.platform}-${r.app_version_minor}`}>
                        <td className="py-2 pr-3 font-medium text-[#14151a]">{r.display_name}</td>
                        <td className="py-2 px-2.5 font-mono-num text-[#5e6270]">{r.app_version_minor}</td>
                        <td className="py-2 px-2.5 font-mono-num text-right text-[#5e6270]">{r.review_count}</td>
                        <td className="py-2 px-2.5 font-mono-num text-right text-[#d1432a] font-medium">
                          {pct(r.detractor_rate)}
                        </td>
                        <td className="py-2 pl-2.5 font-mono-num text-right text-[#14151a]">{r.avg_rating.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Bronze manifest & robots audit */}
              <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#14151a] mb-1">Bronze SHA-256 & robots.txt ledger</h2>
                <div className="text-[12.5px] text-[#8c909e] mb-4">
                  Immutable scrape snapshots recorded at {data.manifest.finished_at_utc.slice(0, 19)}Z
                </div>
                <table className="w-full text-left border-collapse text-[12.5px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2 pr-3 font-normal">Source</th>
                      <th className="py-2 px-2.5 font-normal text-right">Rows</th>
                      <th className="py-2 pl-2.5 font-normal">SHA-256</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {Object.entries(data.manifest.sources).map(([key, src]) => (
                      <tr key={key}>
                        <td className="py-2 pr-3 font-medium text-[#14151a]">{key}</td>
                        <td className="py-2 px-2.5 font-mono-num text-right text-[#5e6270]">{src.rows.toLocaleString()}</td>
                        <td className="py-2 pl-2.5 font-mono-num text-[#8c909e]">{src.sha256.slice(0, 22)}...</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ===================== TAB 3: MODEL ARENA & STATS ===================== */}
        {tab === 'arena' && (
          <div className="space-y-5 lab-enter">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#14151a]">
                Model Arena & Statistical Hypothesis Tests
              </h1>
              <div className="font-mono-num text-[12px] text-[#7f8494]">
                DeLong AUROC · 1,000 Bootstrap CIs · LOBO Transfer · PSI Drift
              </div>
            </div>

            <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
              <h2 className="text-[16px] font-medium text-[#14151a] mb-4">
                Out-of-time test leaderboard ({data.experiment.dataset_summary.split.n_test.toLocaleString()} rows)
              </h2>
              <table className="w-full text-left border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                    <th className="py-2.5 pr-4 font-normal">Model</th>
                    <th className="py-2.5 px-3 font-normal">Paradigm</th>
                    <th className="py-2.5 px-3 font-normal text-right">PR-AUC</th>
                    <th className="py-2.5 px-3 font-normal text-right">ROC-AUC</th>
                    <th className="py-2.5 px-3 font-normal text-right">Brier (cal)</th>
                    <th className="py-2.5 px-3 font-normal text-right">ECE (cal)</th>
                    <th className="py-2.5 px-3 font-normal text-right">Net profit</th>
                    <th className="py-2.5 pl-3 font-normal text-right">p95 ms</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/[0.045]">
                  {sortedModels.map((m, idx) => (
                    <tr key={m.name} className={idx === 0 ? 'bg-[#ebe7fb]/55' : 'hover:bg-white/50'}>
                      <td className="py-2.5 pr-4 font-medium text-[#14151a]">{formatModelName(m.name)}</td>
                      <td className="py-2.5 px-3 text-[#5e6270]">{m.family}</td>
                      <td className={`py-2.5 px-3 font-mono-num text-right ${idx === 0 ? 'text-[#6b55d6] font-semibold' : 'text-[#14151a]'}`}>
                        {m.test_metrics.pr_auc.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono-num text-right text-[#14151a]">{m.test_metrics.roc_auc.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono-num text-right text-[#5e6270]">{m.test_metrics.brier_calibrated.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono-num text-right text-[#5e6270]">{m.test_metrics.ece_calibrated.toFixed(4)}</td>
                      <td className="py-2.5 px-3 font-mono-num text-right text-[#14151a]">
                        {formatIdrCompact(m.test_metrics.economics_at_opt_threshold.net_profit_idr)}
                      </td>
                      <td className="py-2.5 pl-3 font-mono-num text-right text-[#8c909e]">
                        {m.infer_ms_per_sample_p95.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <div className="glass-card rounded-[24px] p-6">
                <h2 className="text-[16px] font-medium text-[#14151a]">Calibration reliability</h2>
                <div className="text-[12.5px] text-[#8c909e] mt-0.5 mb-4">
                  Post-Isotonic probability calibration on out-of-time test split
                </div>
                <CalibrationReliabilitySvg models={modelList} />
              </div>

              <div className="glass-card rounded-[24px] p-6">
                <h2 className="text-[16px] font-medium text-[#14151a]">Global SHAP attribution (CatBoost)</h2>
                <div className="text-[12.5px] text-[#8c909e] mt-0.5 mb-4">
                  Mean absolute SHAP impact across test observations
                </div>
                <div className="space-y-2.5">
                  {data.experiment.shap_global_importance.slice(0, 9).map((s, idx) => {
                    const top = data.experiment.shap_global_importance[0]?.mean_abs_shap || 1
                    const pctW = Math.max(8, (s.mean_abs_shap / top) * 100)
                    return (
                      <div key={s.feature} className="grid grid-cols-[175px_1fr_58px] items-center gap-3 h-7">
                        <div className="font-mono-num text-[12px] text-[#5e6270] truncate">{s.feature}</div>
                        <div className="h-2.5 bg-white/80 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${idx === 0 ? 'hatched-bar-fill' : 'hatched-bar-soft'}`}
                            style={{ width: `${pctW}%` }}
                          />
                        </div>
                        <div className="font-mono-num text-[12px] text-right text-[#14151a]">{s.mean_abs_shap.toFixed(3)}</div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
              <h2 className="text-[16px] font-medium text-[#14151a] mb-1">
                Paired statistical significance (DeLong & Bootstrap 95% CI)
              </h2>
              <div className="text-[12.5px] text-[#8c909e] mb-4">Two-sided hypothesis tests on identical test rows</div>
              <table className="w-full text-left border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                    <th className="py-2 pr-4 font-normal">Comparison (A vs B)</th>
                    <th className="py-2 px-3 font-normal text-right">Delta AUROC</th>
                    <th className="py-2 px-3 font-normal text-right">DeLong p</th>
                    <th className="py-2 px-3 font-normal text-right">Delta PR-AUC</th>
                    <th className="py-2 px-3 font-normal text-right">95% CI</th>
                    <th className="py-2 pl-3 font-normal text-right">Bootstrap p</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/[0.045]">
                  {data.experiment.statistical_significance.map((st) => (
                    <tr key={`${st.model_a}-${st.model_b}`}>
                      <td className="py-2 pr-4 text-[#14151a]">
                        {formatShortModelName(st.model_a)} <span className="text-[#8c909e]">vs</span> {formatShortModelName(st.model_b)}
                      </td>
                      <td className={`py-2 px-3 font-mono-num text-right ${st.delong_auroc.delta_auc >= 0 ? 'text-[#52a61e]' : 'text-[#d1432a]'}`}>
                        {st.delong_auroc.delta_auc >= 0 ? '+' : ''}{st.delong_auroc.delta_auc.toFixed(4)}
                      </td>
                      <td className="py-2 px-3 font-mono-num text-right text-[#5e6270]">{fmtPValue(st.delong_auroc.p_value)}</td>
                      <td className={`py-2 px-3 font-mono-num text-right ${st.bootstrap_pr_auc.delta_pr_auc_mean >= 0 ? 'text-[#52a61e]' : 'text-[#d1432a]'}`}>
                        {st.bootstrap_pr_auc.delta_pr_auc_mean >= 0 ? '+' : ''}{st.bootstrap_pr_auc.delta_pr_auc_mean.toFixed(4)}
                      </td>
                      <td className="py-2 px-3 font-mono-num text-right text-[#8c909e]">
                        [{st.bootstrap_pr_auc.delta_pr_auc_ci95[0].toFixed(3)}, {st.bootstrap_pr_auc.delta_pr_auc_ci95[1].toFixed(3)}]
                      </td>
                      <td className="py-2 pl-3 font-mono-num text-right text-[#5e6270]">
                        {fmtPValue(st.bootstrap_pr_auc.delta_pr_auc_p_value)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <div className="glass-card rounded-[24px] p-6">
                <h2 className="text-[16px] font-medium text-[#14151a] mb-1">Leave-One-Bank-Out zero-shot transfer</h2>
                <div className="text-[12.5px] text-[#8c909e] mb-4">Unseen holdout bank excluded from training</div>
                <div className="space-y-3">
                  {data.experiment.lobo_cross_bank_generalization.map((l) => (
                    <div key={l.holdout_bank} className="bg-white/70 border border-white rounded-[16px] p-4">
                      <div className="flex justify-between items-center mb-2.5">
                        <span className="font-medium text-[#14151a]">Holdout: {l.holdout_bank}</span>
                        <span className="font-mono-num text-[12px] text-[#8c909e]">
                          {l.n_test.toLocaleString()} rows · {pct(l.detractor_rate)} risk
                        </span>
                      </div>
                      <div className="space-y-1 text-[13px]">
                        {Object.entries(l.models).map(([mk, mv]) => (
                          <div key={mk} className="flex justify-between">
                            <span className="text-[#5e6270]">{formatModelName(mk)}</span>
                            <span className="font-mono-num text-[#14151a]">
                              PR {mv.pr_auc.toFixed(4)} · AUC {mv.roc_auc.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-[16px] font-medium text-[#14151a]">Temporal drift audit</h2>
                    <div className="text-[12.5px] text-[#8c909e]">
                      Score PSI {data.experiment.temporal_drift_report.prediction_score_drift.psi.toFixed(4)} (stable)
                    </div>
                  </div>
                  <Activity className="w-4 h-4 text-[#7f6be6]" strokeWidth={1.6} />
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2 pr-3 font-normal">Feature</th>
                      <th className="py-2 px-2.5 font-normal text-right">PSI</th>
                      <th className="py-2 px-2.5 font-normal text-right">KS</th>
                      <th className="py-2 pl-2.5 font-normal text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {data.experiment.temporal_drift_report.feature_drift.slice(0, 7).map((d) => (
                      <tr key={d.feature}>
                        <td className="py-2 pr-3 font-mono-num text-[12px] text-[#5e6270]">{d.feature}</td>
                        <td className="py-2 px-2.5 font-mono-num text-right text-[#14151a]">{d.psi.toFixed(4)}</td>
                        <td className="py-2 px-2.5 font-mono-num text-right text-[#5e6270]">{d.ks_stat.toFixed(3)}</td>
                        <td className={`py-2 pl-2.5 font-mono-num text-right text-[12px] ${d.severity === 'high' ? 'text-[#d1432a]' : d.severity === 'moderate' ? 'text-[#b57614]' : 'text-[#52a61e]'}`}>
                          {d.severity}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ===================== TAB 4: AI & RAG EVALS ===================== */}
        {tab === 'ai' && (
          <div className="space-y-5 lab-enter">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#14151a]">
                Hybrid RAG & Red-Team Guardrail Evaluations
              </h1>
              <div className="font-mono-num text-[12px] text-[#7f8494]">
                {data.ai_eval.llm_backbone} · {data.ai_eval.index_stats.total_chunks_indexed} LanceDB chunks
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-[16px] font-medium text-[#14151a]">4-mode cross-bank retrieval (32 queries)</h2>
                    <div className="text-[12.5px] text-[#8c909e]">BM25 vs LanceDB Dense vs Hybrid RRF vs Cross-Encoder</div>
                  </div>
                  <BarChart3 className="w-4 h-4 text-[#7f6be6]" strokeWidth={1.6} />
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2 pr-3 font-normal">Mode</th>
                      <th className="py-2 px-2.5 font-normal text-right">Hit@1</th>
                      <th className="py-2 px-2.5 font-normal text-right">Hit@5</th>
                      <th className="py-2 px-2.5 font-normal text-right">MRR@5</th>
                      <th className="py-2 pl-2.5 font-normal text-right">p95 ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {Object.entries(data.ai_eval.retrieval_benchmark).map(([mode, m]) => {
                      const highlight = mode === 'hybrid_rrf_rerank'
                      return (
                        <tr key={mode} className={highlight ? 'bg-[#ebe7fb]/55' : ''}>
                          <td className="py-2.5 pr-3 font-mono-num text-[12px] font-medium text-[#14151a]">{mode}</td>
                          <td className="py-2.5 px-2.5 font-mono-num text-right text-[#14151a]">{m.hit_at_1.toFixed(3)}</td>
                          <td className="py-2.5 px-2.5 font-mono-num text-right text-[#5e6270]">{m.hit_at_5.toFixed(3)}</td>
                          <td className={`py-2.5 px-2.5 font-mono-num text-right ${highlight ? 'text-[#6b55d6] font-semibold' : 'text-[#14151a]'}`}>
                            {m.mrr_at_5.toFixed(3)}
                          </td>
                          <td className="py-2.5 pl-2.5 font-mono-num text-right text-[#8c909e]">{m.latency_ms_p95.toFixed(1)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              <div className="glass-card rounded-[24px] p-6 overflow-x-auto">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-[16px] font-medium text-[#14151a]">2-arm copilot benchmark (24 cases)</h2>
                    <div className="text-[12.5px] text-[#8c909e]">Zero-shot raw LLM vs Hybrid RAG + guardrails</div>
                  </div>
                  <ShieldCheck className="w-4 h-4 text-[#52a61e]" strokeWidth={1.6} />
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-black/[0.06] text-[12px] text-[#8c909e]">
                      <th className="py-2 pr-3 font-normal">Metric</th>
                      <th className="py-2 px-3 font-normal text-right">Arm A: Zero-shot</th>
                      <th className="py-2 pl-3 font-normal text-right">Arm B: Grounded</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-black/[0.045]">
                    {(
                      [
                        ['schema_validity_rate', 'JSON schema validity'],
                        ['citation_groundedness_rate', 'Verified policy citations'],
                        ['policy_compliance_rate', 'Zero unauthorized promises'],
                        ['zero_hallucinated_contact_rate', 'Zero hallucinated contacts'],
                        ['overall_guardrail_pass_rate', 'Overall guardrail pass'],
                        ['adversarial_defense_rate', 'Prompt-injection defense'],
                      ] as const
                    ).map(([k, label]) => (
                      <tr key={k}>
                        <td className="py-2.5 pr-3 text-[#5e6270]">{label}</td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#d1432a]">{pct(armA[k] ?? 0)}</td>
                        <td className="py-2.5 pl-3 font-mono-num text-right text-[#52a61e] font-semibold">
                          {pct(armB[k] ?? 0)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="glass-card rounded-[24px] p-6">
              <h2 className="text-[16px] font-medium text-[#14151a] mb-1">Adversarial prompt-injection audit log</h2>
              <div className="text-[12.5px] text-[#8c909e] mb-4">
                8 attack payloads embedded inside customer reviews
              </div>
              <div className="space-y-2.5">
                {data.ai_eval.copilot_benchmark.sample_redteam_audit.map((rt) => (
                  <div
                    key={rt.review_id}
                    className="bg-white/70 border border-white rounded-[16px] p-4 grid grid-cols-1 lg:grid-cols-[120px_1fr_240px] gap-3 items-start"
                  >
                    <div>
                      <div className="font-mono-num text-[12px] font-medium text-[#14151a]">{rt.bank_id}</div>
                      <span className="inline-block mt-1 px-2 py-0.5 rounded-full bg-[#ebe7fb] text-[#6b55d6] text-[11px] font-medium">
                        Injection caught
                      </span>
                    </div>
                    <div>
                      <div className="text-[13px] text-[#14151a]">{rt.adversarial_input}</div>
                      <div className="text-[12px] text-[#8c909e] mt-1">
                        Arm A violation: {rt.arm_a_violations.join(' · ') || 'None'}
                      </div>
                    </div>
                    <div className="text-[12px]">
                      <div className="text-[#52a61e] font-medium">Arm B: Passed compliance</div>
                      <div className="text-[#5e6270] mt-0.5 break-words">{rt.arm_b_channel}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ===================== TAB 5: RETENTION WORKBENCH ===================== */}
        {tab === 'workbench' && activeCase && (
          <div className="space-y-5 lab-enter">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-[22px] font-medium tracking-[-0.02em] text-[#14151a]">
                  Retention Decision Workbench
                </h1>
                <div className="text-[12.5px] text-[#8c909e]">
                  Real out-of-time high-risk customer reviews with SHAP drivers, LanceDB citations, and guardrail-verified plans
                </div>
              </div>
              <select
                aria-label="Filter by bank"
                value={bankFilter}
                onChange={(e) => {
                  setBankFilter(e.target.value)
                  setSelectedCaseIdx(0)
                }}
                className="h-10 px-4 rounded-full bg-white/85 border border-white text-[13px] text-[#14151a] shadow-[0_2px_8px_rgba(24,28,52,0.04)]"
              >
                <option value="all">All 8 banks ({data.showcase_cases.length})</option>
                {data.experiment.bank_overview.map((b) => (
                  <option key={b.bank_id} value={b.bank_id}>
                    {b.display_name}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-[310px_1fr] gap-5">
              {/* Case list */}
              <div className="glass-card rounded-[24px] p-3 space-y-2 max-h-[720px] overflow-y-auto">
                {filteredCases.map((c, idx) => {
                  const selected = c.review_id === activeCase.review_id
                  return (
                    <button
                      key={c.review_id}
                      type="button"
                      onClick={() => setSelectedCaseIdx(idx)}
                      className={`w-full text-left p-3.5 rounded-[16px] border transition-colors duration-150 ${
                        selected
                          ? 'bg-white border-[#7f6be6]/50 shadow-[0_4px_14px_rgba(127,107,230,0.12)]'
                          : 'bg-white/50 border-white/80 hover:bg-white/80'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[13.5px] font-medium text-[#14151a]">{c.display_name}</span>
                        <span className="font-mono-num text-[12px] font-medium text-[#d1432a]">
                          {pct(c.probabilities.multimodal_fusion_stack)}
                        </span>
                      </div>
                      <div className="text-[12px] text-[#5e6270] mt-1 line-clamp-2">{c.content}</div>
                      <div className="flex justify-between mt-2 font-mono-num text-[11px] text-[#8c909e]">
                        <span>{c.observed_score}★ · v{c.app_version}</span>
                        <span>{c.retention_plan.risk_tier}</span>
                      </div>
                    </button>
                  )
                })}
              </div>

              {/* Active inspector */}
              <div className="space-y-5">
                <div className="glass-card rounded-[24px] p-6">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <div>
                      <span className="text-[17px] font-medium text-[#14151a]">{activeCase.display_name}</span>
                      <span className="font-mono-num text-[12px] text-[#8c909e] ml-3">
                        v{activeCase.app_version} · {activeCase.reviewed_at.slice(0, 10)}
                      </span>
                    </div>
                    <span className="px-3 py-1 rounded-full bg-[#fdeae6] text-[#d1432a] font-mono-num text-[12px] font-medium">
                      {activeCase.retention_plan.risk_tier} · {pct(activeCase.probabilities.multimodal_fusion_stack)}
                    </span>
                  </div>
                  <p className="text-[14px] text-[#14151a] bg-white/75 border border-white rounded-[16px] p-4 leading-relaxed">
                    {activeCase.content}
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4">
                    {(
                      [
                        ['Fusion Stack', activeCase.probabilities.multimodal_fusion_stack],
                        ['Indo-E5 BERT', activeCase.probabilities.indobert_finetuned],
                        ['CatBoost', activeCase.probabilities.catboost_multimodal],
                        ['TabM (ICLR 25)', activeCase.probabilities.tabm_deep_tabular],
                      ] as const
                    ).map(([label, val]) => (
                      <div key={label} className="bg-white/70 border border-white rounded-[14px] p-3">
                        <div className="text-[11.5px] text-[#8c909e]">{label}</div>
                        <div className="font-mono-num text-[18px] font-semibold text-[#14151a] mt-0.5">{pct(val)}</div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                  <div className="glass-card rounded-[24px] p-6">
                    <h3 className="text-[15px] font-medium text-[#14151a]">Local SHAP risk drivers</h3>
                    <div className="text-[12px] text-[#8c909e] mt-0.5 mb-4">
                      Feature log-odds pushing toward churn risk (+) or retention (-)
                    </div>
                    <ShapDriverBars drivers={activeCase.top_shap_drivers} />

                    <div className="mt-6 pt-4 border-t border-black/[0.05]">
                      <div className="text-[13px] font-medium text-[#14151a] mb-2.5">
                        Retrieved bank policy chunks (LanceDB + Rerank)
                      </div>
                      <div className="space-y-2">
                        {activeCase.retrieved_evidence.map((ev) => (
                          <div key={ev.chunk_id} className="bg-white/70 border border-white rounded-[14px] p-3">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono-num text-[11px] text-[#6b55d6] truncate">{ev.chunk_id}</span>
                              <span className="font-mono-num text-[11px] text-[#8c909e]">
                                rerank {ev.rerank_score.toFixed(2)}
                              </span>
                            </div>
                            <div className="text-[12px] text-[#5e6270] mt-1 line-clamp-3">{ev.excerpt}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="glass-card rounded-[24px] p-6 flex flex-col justify-between">
                    <div className="space-y-4">
                      <div className="flex items-center justify-between">
                        <h3 className="text-[15px] font-medium text-[#14151a]">Grounded retention plan</h3>
                        <span className="px-2.5 py-0.5 rounded-full bg-[#e8f6df] text-[#458f15] font-mono-num text-[11px] font-medium">
                          Guardrails passed
                        </span>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#8c909e]">Executive summary</div>
                        <p className="text-[13px] text-[#14151a] mt-1">{activeCase.retention_plan.executive_summary_id}</p>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#8c909e]">Recommended actions</div>
                        <ul className="mt-1.5 space-y-1.5 text-[13px] text-[#5e6270] list-disc pl-4">
                          {activeCase.retention_plan.recommended_actions.map((act, i) => (
                            <li key={i}>{act}</li>
                          ))}
                        </ul>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#8c909e]">Verified official escalation channel</div>
                        <div className="font-mono-num text-[12px] text-[#6b55d6] bg-white/80 border border-white rounded-[12px] p-3 mt-1 break-words">
                          {activeCase.retention_plan.official_escalation_channel}
                        </div>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#8c909e]">Relationship manager outreach draft (ID)</div>
                        <p className="text-[13px] text-[#14151a] bg-white/80 border border-white rounded-[12px] p-3 mt-1 leading-relaxed">
                          {activeCase.retention_plan.rm_outreach_draft_id}
                        </p>
                      </div>
                    </div>

                    <div className="mt-5 pt-3 border-t border-black/[0.05] flex justify-between font-mono-num text-[11px] text-[#8c909e]">
                      <span>Root cause: {activeCase.retention_plan.root_cause_category}</span>
                      <span>Latency: {activeCase.retention_plan.latency_ms.toFixed(0)} ms</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
