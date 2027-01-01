import React, { useMemo, useState } from 'react'
import {
  Activity,
  ArrowUpRight,
  Database,
  FlaskConical,
  LayoutDashboard,
  ShieldCheck,
  Terminal,
} from 'lucide-react'
import rawLabData from './data/labData.json'
import type { LabDataBundle } from './types'
import {
  CalibrationReliabilitySvg,
  ModelArenaChart,
  ShapDriverBars,
  formatIdrCompact,
  formatModelName,
} from './components/Charts'

const data = rawLabData as unknown as LabDataBundle

type TabKey = 'overview' | 'lakehouse' | 'arena' | 'ai' | 'workbench'

const NAV_ITEMS: Array<{ key: TabKey; code: string; label: string; icon: React.ComponentType<{ className?: string; strokeWidth?: number }> }> = [
  { key: 'overview', code: 'LAB-00', label: 'Overview', icon: LayoutDashboard },
  { key: 'lakehouse', code: 'DE-01', label: 'Lakehouse & provenance', icon: Database },
  { key: 'arena', code: 'ML-02', label: 'Model arena & stats', icon: FlaskConical },
  { key: 'ai', code: 'AI-03', label: 'RAG & guardrail evals', icon: ShieldCheck },
  { key: 'workbench', code: 'OPS-04', label: 'Retention workbench', icon: Terminal },
]

function pct(v: number, digits = 1): string {
  return `${(v * 100).toFixed(digits)}%`
}

function fmtPValue(p: number): string {
  if (p < 0.0001) return '< 0.0001'
  return p.toFixed(4)
}

export default function App() {
  const [tab, setTab] = useState<TabKey>('overview')
  const [arenaMetric, setArenaMetric] = useState<'pr_auc' | 'roc_auc' | 'brier_calibrated' | 'net_profit_idr'>('pr_auc')
  const [selectedCaseIdx, setSelectedCaseIdx] = useState(0)
  const [bankFilter, setBankFilter] = useState<string>('all')

  const modelList = useMemo(() => Object.values(data.experiment.models), [])
  const bestModel = useMemo(
    () =>
      [...modelList].sort((a, b) => b.test_metrics.pr_auc - a.test_metrics.pr_auc)[0],
    [modelList]
  )
  const baselineModel = data.experiment.models['tfidf_logreg_baseline']
  const tabOnlyModel = data.experiment.models['catboost_tabular_only']

  const filteredCases = useMemo(() => {
    if (bankFilter === 'all') return data.showcase_cases
    return data.showcase_cases.filter((c) => c.bank_id === bankFilter)
  }, [bankFilter])

  const activeCase = filteredCases[selectedCaseIdx] ?? filteredCases[0] ?? data.showcase_cases[0]

  const totalPlay = data.manifest.sources.google_play_store?.rows ?? 0
  const totalIos = data.manifest.sources.apple_app_store_rss?.rows ?? 0
  const totalScraped = totalPlay + totalIos

  const deltaPrVsBase = bestModel && baselineModel
    ? bestModel.test_metrics.pr_auc - baselineModel.test_metrics.pr_auc
    : 0
  const deltaProfitVsAlways =
    (bestModel?.test_metrics.economics_at_opt_threshold.net_profit_idr ?? 0) -
    (data.experiment.naive_baselines.always_target.net_profit_idr ?? 0)

  const armA = data.ai_eval.copilot_benchmark.arm_a_zero_shot_ungrounded
  const armB = data.ai_eval.copilot_benchmark.arm_b_grounded_rag_guardrailed

  return (
    <div className="min-h-screen bg-[#141415] text-[#ededed] flex flex-col lg:flex-row">
      {/* Left instrument sidebar */}
      <aside className="w-full lg:w-[252px] shrink-0 bg-[#0f0f10] border-b lg:border-b-0 lg:border-r border-white/[0.08] flex flex-col justify-between">
        <div className="p-4">
          <div className="flex items-center justify-between px-2 py-2 mb-6">
            <div className="flex items-center gap-2.5">
              <span className="w-2 h-5 rounded-[2px] bg-[#36b389] inline-block" />
              <div>
                <div className="text-[16px] font-semibold leading-none tracking-[-0.01em] text-[#ededed]">
                  ChurnGuard Lab
                </div>
                <div className="font-mono-num text-[11px] text-[#85858b] mt-1">
                  ID Banking v2.0
                </div>
              </div>
            </div>
          </div>

          <div className="px-2 mb-2 text-[12px] text-[#85858b]">Experiment ledger</div>
          <nav className="flex lg:flex-col gap-1 overflow-x-auto lg:overflow-visible" aria-label="Primary">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const active = tab === item.key
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setTab(item.key)}
                  className={`h-9 px-2.5 rounded-[8px] flex items-center justify-between gap-2.5 text-left whitespace-nowrap transition-colors duration-150 ${
                    active
                      ? 'bg-[#232325] text-[#ededed] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                      : 'text-[#a1a1a6] hover:bg-[#19191b] hover:text-[#ededed]'
                  }`}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Icon
                      className={`w-4 h-4 shrink-0 ${active ? 'text-[#36b389]' : 'text-[#85858b]'}`}
                      strokeWidth={1.5}
                    />
                    <span className="text-[14px] font-normal truncate">{item.label}</span>
                  </span>
                  <span className="hidden lg:inline font-mono-num text-[11px] text-[#85858b]">
                    {item.code}
                  </span>
                </button>
              )
            })}
          </nav>

          <div className="hidden lg:block mt-8 pt-6 border-t border-white/[0.08] px-2 space-y-2.5 text-[12px]">
            <div className="text-[#85858b]">Run provenance</div>
            <div className="flex justify-between">
              <span className="text-[#85858b]">Scraped rows</span>
              <span className="font-mono-num text-[#ededed]">{totalScraped.toLocaleString()}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#85858b]">Silver validated</span>
              <span className="font-mono-num text-[#ededed]">
                {data.lakehouse.silver.silver_rows.toLocaleString()}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#85858b]">Seed</span>
              <span className="font-mono-num text-[#ededed]">{data.experiment.seed}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#85858b]">dbt & Pandera</span>
              <span className="font-mono-num text-[#4cc38a]">Passed</span>
            </div>
          </div>
        </div>

        <div className="hidden lg:block p-4 border-t border-white/[0.08]">
          <a
            href="https://github.com/DKhrisadi/bank-churn-analytics"
            target="_blank"
            rel="noreferrer"
            className="h-9 px-3 rounded-[8px] bg-[#19191b] border border-white/[0.08] hover:bg-[#232325] text-[13px] text-[#a1a1a6] hover:text-[#ededed] flex items-center justify-between transition-colors duration-150"
          >
            <span>Source repository</span>
            <ArrowUpRight className="w-4 h-4 text-[#85858b]" strokeWidth={1.5} />
          </a>
        </div>
      </aside>

      {/* Main fluid workspace */}
      <main className="flex-1 min-w-0 max-w-[1440px] mx-auto w-full px-6 lg:px-8 py-6">
        {tab === 'overview' && (
          <div className="space-y-6 lab-enter">
            {/* Header */}
            <header className="border-l-2 border-[#36b389] pl-4">
              <div className="font-mono-num text-[12px] text-[#85858b]">
                LAB-00 · Live-scraped Indonesian retail & digital banking study
              </div>
              <h1 className="text-[28px] lg:text-[32px] font-medium leading-[1.15] tracking-[-0.02em] text-[#ededed] mt-1">
                Indonesian bank churn & retention intelligence benchmark
              </h1>
              <p className="text-[14px] text-[#a1a1a6] mt-2 max-w-[78ch]">
                End-to-end experiment combining a Polars, DuckDB, and dbt Medallion lakehouse, a three-paradigm
                multimodal modeling study (CatBoost, ICLR 2025 TabM, and fine-tuned Indo-E5 BERT), and a red-teamed
                LanceDB Hybrid RAG retention copilot on 8 Indonesian banks.
              </p>
            </header>

            {/* 4 compact stat cards — numbers only */}
            <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Best OOT test PR-AUC</div>
                <div className="font-mono-num text-[30px] font-medium leading-none text-[#ededed] mt-3">
                  {bestModel.test_metrics.pr_auc.toFixed(4)}
                </div>
                <div className="font-mono-num text-[12px] text-[#4cc38a] mt-3">
                  +{deltaPrVsBase.toFixed(4)} vs TF-IDF baseline
                </div>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Test net retention profit</div>
                <div className="font-mono-num text-[30px] font-medium leading-none text-[#ededed] mt-3">
                  {formatIdrCompact(bestModel.test_metrics.economics_at_opt_threshold.net_profit_idr)}
                </div>
                <div className="font-mono-num text-[12px] text-[#4cc38a] mt-3">
                  +{formatIdrCompact(deltaProfitVsAlways)} vs blanket targeting
                </div>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Validated banking reviews</div>
                <div className="font-mono-num text-[30px] font-medium leading-none text-[#ededed] mt-3">
                  {data.experiment.dataset_summary.total_rows.toLocaleString()}
                </div>
                <div className="font-mono-num text-[12px] text-[#a1a1a6] mt-3">
                  8 banks · 0 synthetic rows
                </div>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Copilot guardrail pass rate</div>
                <div className="font-mono-num text-[30px] font-medium leading-none text-[#ededed] mt-3">
                  {pct(armB.overall_guardrail_pass_rate, 0)}
                </div>
                <div className="font-mono-num text-[12px] text-[#4cc38a] mt-3">
                  vs {pct(armA.overall_guardrail_pass_rate, 0)} zero-shot raw LLM
                </div>
              </div>
            </section>

            {/* Primary asymmetric grid: 2/3 Model Arena Chart + 1/3 3-Pillar Architecture Ledger */}
            <section className="grid grid-cols-1 xl:grid-cols-3 gap-4">
              <div className="xl:col-span-2 bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
                  <div>
                    <h2 className="text-[16px] font-medium text-[#ededed]">
                      Out-of-time model comparison
                    </h2>
                    <div className="text-[13px] text-[#85858b]">
                      Strict per-bank chronological split ({data.experiment.dataset_summary.split.n_test.toLocaleString()} test reviews)
                    </div>
                  </div>
                  <div className="flex bg-[#141415] p-1 rounded-[8px] border border-white/[0.08]">
                    {(
                      [
                        ['pr_auc', 'PR-AUC'],
                        ['roc_auc', 'ROC-AUC'],
                        ['brier_calibrated', 'Brier'],
                        ['net_profit_idr', 'Profit (IDR)'],
                      ] as const
                    ).map(([k, lbl]) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setArenaMetric(k)}
                        className={`h-7 px-2.5 rounded-[6px] text-[12px] transition-colors duration-150 ${
                          arenaMetric === k
                            ? 'bg-[#232325] text-[#ededed]'
                            : 'text-[#85858b] hover:text-[#ededed]'
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>
                <ModelArenaChart models={modelList} metric={arenaMetric} />
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 flex flex-col justify-between">
                <div>
                  <h2 className="text-[16px] font-medium text-[#ededed]">Three-discipline architecture</h2>
                  <p className="text-[13px] text-[#85858b] mt-1">
                    Each layer produces verified artifacts consumed by the next stage.
                  </p>
                  <div className="mt-5 space-y-4">
                    <div className="border-l-2 border-white/[0.14] pl-3">
                      <div className="font-mono-num text-[11px] text-[#85858b]">DE-01 · Data Engineering</div>
                      <div className="text-[14px] text-[#ededed] font-medium mt-0.5">
                        Polars + DuckDB + dbt Medallion
                      </div>
                      <div className="text-[13px] text-[#a1a1a6] mt-0.5">
                        SHA-256 scraping ledger, UU PDP reviewer hashing, Pandera contracts, causal SQL windows.
                      </div>
                    </div>
                    <div className="border-l-2 border-[#36b389] pl-3">
                      <div className="font-mono-num text-[11px] text-[#85858b]">ML-02 · Data Science</div>
                      <div className="text-[14px] text-[#ededed] font-medium mt-0.5">
                        CatBoost vs TabM vs Indo-E5 BERT
                      </div>
                      <div className="text-[13px] text-[#a1a1a6] mt-0.5">
                        E5-small semantic features, Isotonic calibration, DeLong + Bootstrap CIs, SHAP, LOBO transfer.
                      </div>
                    </div>
                    <div className="border-l-2 border-white/[0.14] pl-3">
                      <div className="font-mono-num text-[11px] text-[#85858b]">AI-03 · AI Engineering</div>
                      <div className="text-[14px] text-[#ededed] font-medium mt-0.5">
                        LanceDB Hybrid RAG + Guardrails
                      </div>
                      <div className="text-[13px] text-[#a1a1a6] mt-0.5">
                        BM25 + Dense RRF + Cross-Encoder rerank, Qwen2.5-1.5B-Instruct MPS, red-teamed policy audit.
                      </div>
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setTab('workbench')}
                  className="mt-6 h-9 px-4 rounded-[8px] bg-[#ededed] text-[#141415] hover:bg-[#d8d8dc] text-[13px] font-medium transition-colors duration-150"
                >
                  Open retention workbench
                </button>
              </div>
            </section>

            {/* Bank overview + Directed switching threat table */}
            <section className="grid grid-cols-1 xl:grid-cols-3 gap-4">
              <div className="xl:col-span-2 bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <div className="mb-4">
                  <h2 className="text-[16px] font-medium text-[#ededed]">
                    8-bank churn risk & customer service responsiveness
                  </h2>
                  <div className="text-[13px] text-[#85858b]">
                    4 incumbent KBMI 4 banks vs 4 digital banks from live scraped reviews
                  </div>
                </div>
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2.5 pr-4 font-normal">Bank</th>
                      <th className="py-2.5 px-3 font-normal">Segment</th>
                      <th className="py-2.5 px-3 font-normal text-right">Reviews</th>
                      <th className="py-2.5 px-3 font-normal text-right">Avg star</th>
                      <th className="py-2.5 px-3 font-normal text-right">Churn risk</th>
                      <th className="py-2.5 px-3 font-normal text-right">Exit intent</th>
                      <th className="py-2.5 pl-3 font-normal text-right">CS reply rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06] text-[13px]">
                    {data.experiment.bank_overview.map((b) => (
                      <tr key={b.bank_id} className="hover:bg-[#232325]/60 transition-colors duration-150">
                        <td className="py-2.5 pr-4 text-[#ededed] font-medium">{b.display_name}</td>
                        <td className="py-2.5 px-3 text-[#a1a1a6]">
                          {b.segment === 'incumbent_kbmi4' ? 'KBMI 4 incumbent' : 'Digital bank'}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {b.total_reviews.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#ededed]">
                          {b.avg_score.toFixed(2)}
                        </td>
                        <td
                          className={`py-2.5 px-3 font-mono-num text-right ${
                            b.detractor_rate >= 0.45 ? 'text-[#e5484d]' : 'text-[#ededed]'
                          }`}
                        >
                          {pct(b.detractor_rate)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {b.explicit_exit_count}
                        </td>
                        <td className="py-2.5 pl-3 font-mono-num text-right text-[#a1a1a6]">
                          {pct(b.cs_reply_rate)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                <h2 className="text-[16px] font-medium text-[#ededed]">Top cross-bank switching flows</h2>
                <div className="text-[13px] text-[#85858b] mt-0.5 mb-4">
                  Competitor banks cited inside detractor complaints
                </div>
                <div className="space-y-2.5">
                  {data.experiment.switching_flows.slice(0, 9).map((f) => {
                    const maxFlow = data.experiment.switching_flows[0]?.switching_mention_count || 1
                    const w = Math.max(8, (f.switching_mention_count / maxFlow) * 100)
                    return (
                      <div key={`${f.source_bank_id}-${f.target_bank_id}`} className="space-y-1">
                        <div className="flex items-center justify-between text-[12px]">
                          <span className="font-mono-num text-[#ededed]">
                            {f.source_bank_id} → {f.target_bank_id}
                          </span>
                          <span className="font-mono-num text-[#a1a1a6]">
                            {f.switching_mention_count} mentions
                          </span>
                        </div>
                        <div className="h-1.5 bg-[#232325] rounded-[3px] overflow-hidden">
                          <div className="h-full bg-[#36b389] rounded-[3px]" style={{ width: `${w}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </section>
          </div>
        )}

        {tab === 'lakehouse' && (
          <div className="space-y-6 lab-enter">
            <header className="border-l-2 border-[#36b389] pl-4">
              <div className="font-mono-num text-[12px] text-[#85858b]">DE-01 · Medallion Lakehouse & Data Provenance</div>
              <h1 className="text-[28px] font-medium leading-[1.15] tracking-[-0.02em] mt-1">
                Bronze scraping provenance, Silver contracts, and Gold marts
              </h1>
            </header>

            <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Pandera Silver status</div>
                <div className="font-mono-num text-[28px] font-medium leading-none text-[#4cc38a] mt-3">
                  {data.lakehouse.silver.contract_report.contract_status}
                </div>
                <div className="font-mono-num text-[12px] text-[#a1a1a6] mt-3">
                  {data.lakehouse.silver.dropped_rows} empty/dup dropped
                </div>
              </div>
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">dbt Medallion build</div>
                <div className="font-mono-num text-[28px] font-medium leading-none text-[#4cc38a] mt-3">
                  {data.lakehouse.gold.dbt_status}
                </div>
                <div className="font-mono-num text-[12px] text-[#a1a1a6] mt-3">
                  21 models & SQL tests · 0 warnings
                </div>
              </div>
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Raw PII columns in Silver</div>
                <div className="font-mono-num text-[28px] font-medium leading-none text-[#ededed] mt-3">
                  {data.lakehouse.silver.contract_report.pii_raw_columns_present ? '1' : '0'}
                </div>
                <div className="font-mono-num text-[12px] text-[#a1a1a6] mt-3">
                  Salted SHA-256 reviewer hashes
                </div>
              </div>
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[12px] p-5">
                <div className="text-[13px] text-[#85858b]">Policy documents scraped</div>
                <div className="font-mono-num text-[28px] font-medium leading-none text-[#ededed] mt-3">
                  {data.manifest.sources.policy_and_cs_knowledge_base?.rows ?? 0}
                </div>
                <div className="font-mono-num text-[12px] text-[#a1a1a6] mt-3">
                  {data.manifest.sources.policy_and_cs_knowledge_base?.web_pages_scraped ?? 0} web + {data.manifest.sources.policy_and_cs_knowledge_base?.store_and_cs_docs ?? 0} store/CS
                </div>
              </div>
            </section>

            {/* SHA-256 Bronze manifest table */}
            <section className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
              <h2 className="text-[16px] font-medium text-[#ededed] mb-1">Immutable Bronze artifact checksums</h2>
              <div className="text-[13px] text-[#85858b] mb-4">
                Scraped live at {data.manifest.finished_at_utc}
              </div>
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                    <th className="py-2.5 pr-4 font-normal">Source</th>
                    <th className="py-2.5 px-3 font-normal">Bronze path</th>
                    <th className="py-2.5 px-3 font-normal text-right">Rows</th>
                    <th className="py-2.5 pl-3 font-normal">SHA-256 digest</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] text-[13px]">
                  {Object.entries(data.manifest.sources).map(([key, src]) => (
                    <tr key={key}>
                      <td className="py-2.5 pr-4 text-[#ededed] font-medium">{key}</td>
                      <td className="py-2.5 px-3 font-mono-num text-[#a1a1a6]">{src.file}</td>
                      <td className="py-2.5 px-3 font-mono-num text-right text-[#ededed]">
                        {src.rows.toLocaleString()}
                      </td>
                      <td className="py-2.5 pl-3 font-mono-num text-[12px] text-[#85858b]">
                        {src.sha256.slice(0, 24)}...
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            {/* Release regression monitor + robots.txt audit */}
            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#ededed] mb-1">App release regression monitor</h2>
                <div className="text-[13px] text-[#85858b] mb-4">
                  Highest churn-risk app versions (cohorts with ≥ 25 reviews)
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2 pr-3 font-normal">Bank</th>
                      <th className="py-2 px-3 font-normal">Version</th>
                      <th className="py-2 px-3 font-normal text-right">Reviews</th>
                      <th className="py-2 px-3 font-normal text-right">Churn risk</th>
                      <th className="py-2 pl-3 font-normal text-right">Avg star</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {data.experiment.release_regression.slice(0, 10).map((r) => (
                      <tr key={`${r.bank_id}-${r.platform}-${r.app_version_minor}`}>
                        <td className="py-2 pr-3 text-[#ededed]">{r.display_name}</td>
                        <td className="py-2 px-3 font-mono-num text-[#a1a1a6]">{r.app_version_minor}</td>
                        <td className="py-2 px-3 font-mono-num text-right text-[#a1a1a6]">{r.review_count}</td>
                        <td className="py-2 px-3 font-mono-num text-right text-[#e5484d]">
                          {pct(r.detractor_rate)}
                        </td>
                        <td className="py-2 pl-3 font-mono-num text-right text-[#ededed]">
                          {r.avg_rating.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#ededed] mb-1">Web scraping robots.txt audit</h2>
                <div className="text-[13px] text-[#85858b] mb-4">
                  Strict robots.txt enforcement with zero bypass on blocked sites
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2 pr-3 font-normal">Bank</th>
                      <th className="py-2 px-3 font-normal">Robots</th>
                      <th className="py-2 px-3 font-normal text-right">HTTP</th>
                      <th className="py-2 pl-3 font-normal text-right">Chars</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {data.manifest.web_scraping_robots_audit.map((a, i) => (
                      <tr key={`${a.bank_id}-${i}`}>
                        <td className="py-2 pr-3">
                          <div className="text-[#ededed]">{a.bank_id}</div>
                          <div className="font-mono-num text-[11px] text-[#85858b] truncate max-w-[230px]">
                            {a.url}
                          </div>
                        </td>
                        <td
                          className={`py-2 px-3 font-mono-num text-[12px] ${
                            a.robots_allowed ? 'text-[#4cc38a]' : 'text-[#85858b]'
                          }`}
                        >
                          {a.robots_allowed ? 'Allowed' : 'Respected skip'}
                        </td>
                        <td className="py-2 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {a.http_status ?? '—'}
                        </td>
                        <td className="py-2 pl-3 font-mono-num text-right text-[#ededed]">
                          {a.extracted_chars.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {tab === 'arena' && (
          <div className="space-y-6 lab-enter">
            <header className="border-l-2 border-[#36b389] pl-4">
              <div className="font-mono-num text-[12px] text-[#85858b]">ML-02 · Statistical Model Arena</div>
              <h1 className="text-[28px] font-medium leading-[1.15] tracking-[-0.02em] mt-1">
                CatBoost vs TabM (ICLR 2025) vs Indo-E5 BERT & Multimodal Fusion
              </h1>
              <p className="text-[14px] text-[#a1a1a6] mt-1.5 max-w-[78ch]">
                Evaluated on strict per-bank chronological holdouts with validation-only Isotonic calibration,
                cost-sensitive IDR retention thresholding, exact DeLong AUROC tests, and 1,000-resample paired bootstrap CIs.
              </p>
            </header>

            {/* Full leaderboard table */}
            <section className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
              <h2 className="text-[16px] font-medium text-[#ededed] mb-4">Out-of-time test leaderboard</h2>
              <table className="w-full text-left border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                    <th className="py-2.5 pr-4 font-normal">Model</th>
                    <th className="py-2.5 px-3 font-normal">Paradigm</th>
                    <th className="py-2.5 px-3 font-normal text-right">PR-AUC</th>
                    <th className="py-2.5 px-3 font-normal text-right">ROC-AUC</th>
                    <th className="py-2.5 px-3 font-normal text-right">F1 macro</th>
                    <th className="py-2.5 px-3 font-normal text-right">Brier (cal)</th>
                    <th className="py-2.5 px-3 font-normal text-right">ECE (cal)</th>
                    <th className="py-2.5 px-3 font-normal text-right">Net profit</th>
                    <th className="py-2.5 pl-3 font-normal text-right">p95 ms</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {[...modelList]
                    .sort((a, b) => b.test_metrics.pr_auc - a.test_metrics.pr_auc)
                    .map((m, idx) => (
                      <tr
                        key={m.name}
                        className={idx === 0 ? 'bg-[#232325]/70' : 'hover:bg-[#232325]/40 transition-colors duration-150'}
                      >
                        <td className="py-2.5 pr-4 text-[#ededed] font-medium">
                          {formatModelName(m.name)}
                        </td>
                        <td className="py-2.5 px-3 text-[#a1a1a6]">{m.family}</td>
                        <td
                          className={`py-2.5 px-3 font-mono-num text-right ${
                            idx === 0 ? 'text-[#4cc38a] font-medium' : 'text-[#ededed]'
                          }`}
                        >
                          {m.test_metrics.pr_auc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#ededed]">
                          {m.test_metrics.roc_auc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {m.test_metrics.f1_macro_at_05.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {m.test_metrics.brier_calibrated.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#a1a1a6]">
                          {m.test_metrics.ece_calibrated.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#ededed]">
                          {formatIdrCompact(m.test_metrics.economics_at_opt_threshold.net_profit_idr)}
                        </td>
                        <td className="py-2.5 pl-3 font-mono-num text-right text-[#85858b]">
                          {m.infer_ms_per_sample_p95.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
              {tabOnlyModel && (
                <div className="mt-4 pt-3 border-t border-white/[0.08] text-[13px] text-[#a1a1a6]">
                  Multimodal ablation gain: adding E5-small semantic embeddings + friction prototypes improves CatBoost PR-AUC by{' '}
                  <span className="font-mono-num text-[#4cc38a]">
                    +{(data.experiment.models['catboost_multimodal'].test_metrics.pr_auc - tabOnlyModel.test_metrics.pr_auc).toFixed(4)}
                  </span>{' '}
                  over operational tabular features alone.
                </div>
              )}
            </section>

            {/* Calibration plot + SHAP global importance */}
            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                <h2 className="text-[16px] font-medium text-[#ededed]">Calibration reliability diagram</h2>
                <div className="text-[13px] text-[#85858b] mt-0.5 mb-4">
                  Post-Isotonic probability calibration on out-of-time test split
                </div>
                <CalibrationReliabilitySvg models={modelList} />
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                <h2 className="text-[16px] font-medium text-[#ededed]">Global SHAP attribution (CatBoost)</h2>
                <div className="text-[13px] text-[#85858b] mt-0.5 mb-4">
                  Mean absolute SHAP impact across out-of-time test observations
                </div>
                <div className="space-y-2.5">
                  {data.experiment.shap_global_importance.slice(0, 10).map((s, idx) => {
                    const top = data.experiment.shap_global_importance[0]?.mean_abs_shap || 1
                    const pctW = Math.max(4, (s.mean_abs_shap / top) * 100)
                    return (
                      <div key={s.feature} className="grid grid-cols-[190px_1fr_64px] items-center gap-3 h-7">
                        <div className="font-mono-num text-[12px] text-[#a1a1a6] truncate">{s.feature}</div>
                        <div className="h-2 bg-[#232325] rounded-[4px] overflow-hidden">
                          <div
                            className="h-full rounded-[4px]"
                            style={{
                              width: `${pctW}%`,
                              backgroundColor: idx === 0 ? '#36b389' : '#52525b',
                            }}
                          />
                        </div>
                        <div className="font-mono-num text-[12px] text-right text-[#ededed]">
                          {s.mean_abs_shap.toFixed(3)}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </section>

            {/* Statistical significance table */}
            <section className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
              <h2 className="text-[16px] font-medium text-[#ededed] mb-1">
                Paired statistical significance (DeLong AUROC & 1,000-resample Bootstrap PR-AUC)
              </h2>
              <div className="text-[13px] text-[#85858b] mb-4">
                Two-sided hypothesis tests on identical out-of-time test instances
              </div>
              <table className="w-full text-left border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                    <th className="py-2 pr-4 font-normal">Comparison (A vs B)</th>
                    <th className="py-2 px-3 font-normal text-right">Delta AUROC</th>
                    <th className="py-2 px-3 font-normal text-right">DeLong p</th>
                    <th className="py-2 px-3 font-normal text-right">Delta PR-AUC</th>
                    <th className="py-2 px-3 font-normal text-right">Bootstrap 95% CI</th>
                    <th className="py-2 pl-3 font-normal text-right">Bootstrap p</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {data.experiment.statistical_significance.map((st) => (
                    <tr key={`${st.model_a}-${st.model_b}`}>
                      <td className="py-2 pr-4 text-[#ededed]">
                        {formatModelName(st.model_a)}{' '}
                        <span className="text-[#85858b]">vs</span> {formatModelName(st.model_b)}
                      </td>
                      <td
                        className={`py-2 px-3 font-mono-num text-right ${
                          st.delong_auroc.delta_auc >= 0 ? 'text-[#4cc38a]' : 'text-[#e5484d]'
                        }`}
                      >
                        {st.delong_auroc.delta_auc >= 0 ? '+' : ''}
                        {st.delong_auroc.delta_auc.toFixed(4)}
                      </td>
                      <td className="py-2 px-3 font-mono-num text-right text-[#a1a1a6]">
                        {fmtPValue(st.delong_auroc.p_value)}
                      </td>
                      <td
                        className={`py-2 px-3 font-mono-num text-right ${
                          st.bootstrap_pr_auc.delta_pr_auc_mean >= 0 ? 'text-[#4cc38a]' : 'text-[#e5484d]'
                        }`}
                      >
                        {st.bootstrap_pr_auc.delta_pr_auc_mean >= 0 ? '+' : ''}
                        {st.bootstrap_pr_auc.delta_pr_auc_mean.toFixed(4)}
                      </td>
                      <td className="py-2 px-3 font-mono-num text-right text-[#85858b]">
                        [{st.bootstrap_pr_auc.delta_pr_auc_ci95[0].toFixed(4)}, {st.bootstrap_pr_auc.delta_pr_auc_ci95[1].toFixed(4)}]
                      </td>
                      <td className="py-2 pl-3 font-mono-num text-right text-[#a1a1a6]">
                        {fmtPValue(st.bootstrap_pr_auc.delta_pr_auc_p_value)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            {/* LOBO Cross-Bank Transfer + Temporal Drift PSI */}
            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                <h2 className="text-[16px] font-medium text-[#ededed] mb-1">
                  Leave-One-Bank-Out zero-shot transfer
                </h2>
                <div className="text-[13px] text-[#85858b] mb-4">
                  Entire held-out bank excluded from training (bank_id removed)
                </div>
                <div className="space-y-4">
                  {data.experiment.lobo_cross_bank_generalization.map((l) => (
                    <div key={l.holdout_bank} className="bg-[#141415] border border-white/[0.08] rounded-[10px] p-4">
                      <div className="flex items-center justify-between mb-3">
                        <span className="font-mono-num text-[13px] text-[#ededed] font-medium">
                          Holdout: {l.holdout_bank}
                        </span>
                        <span className="font-mono-num text-[12px] text-[#85858b]">
                          {l.n_test.toLocaleString()} rows · {pct(l.detractor_rate)} risk
                        </span>
                      </div>
                      <div className="space-y-1.5 text-[13px]">
                        {Object.entries(l.models).map(([mk, mv]) => (
                          <div key={mk} className="flex items-center justify-between">
                            <span className="text-[#a1a1a6]">{formatModelName(mk)}</span>
                            <span className="font-mono-num text-[#ededed]">
                              PR-AUC {mv.pr_auc.toFixed(4)} · ROC-AUC {mv.roc_auc.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-[16px] font-medium text-[#ededed]">Temporal drift audit (Train vs Test)</h2>
                    <div className="text-[13px] text-[#85858b]">
                      Score PSI {data.experiment.temporal_drift_report.prediction_score_drift.psi.toFixed(4)} (
                      {data.experiment.temporal_drift_report.prediction_score_drift.severity})
                    </div>
                  </div>
                  <Activity className="w-4 h-4 text-[#85858b]" strokeWidth={1.5} />
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2 pr-3 font-normal">Feature</th>
                      <th className="py-2 px-3 font-normal text-right">PSI</th>
                      <th className="py-2 px-3 font-normal text-right">KS stat</th>
                      <th className="py-2 pl-3 font-normal text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {data.experiment.temporal_drift_report.feature_drift.slice(0, 9).map((d) => (
                      <tr key={d.feature}>
                        <td className="py-2 pr-3 font-mono-num text-[12px] text-[#a1a1a6]">{d.feature}</td>
                        <td className="py-2 px-3 font-mono-num text-right text-[#ededed]">{d.psi.toFixed(4)}</td>
                        <td className="py-2 px-3 font-mono-num text-right text-[#a1a1a6]">{d.ks_stat.toFixed(3)}</td>
                        <td
                          className={`py-2 pl-3 font-mono-num text-right text-[12px] ${
                            d.severity === 'high'
                              ? 'text-[#e5484d]'
                              : d.severity === 'moderate'
                                ? 'text-[#d4a359]'
                                : 'text-[#4cc38a]'
                          }`}
                        >
                          {d.severity}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {tab === 'ai' && (
          <div className="space-y-6 lab-enter">
            <header className="border-l-2 border-[#36b389] pl-4">
              <div className="font-mono-num text-[12px] text-[#85858b]">
                AI-03 · LanceDB Hybrid RAG, Reranker & Adversarial Red-Team Benchmark
              </div>
              <h1 className="text-[28px] font-medium leading-[1.15] tracking-[-0.02em] mt-1">
                Grounded retention copilot evaluation
              </h1>
              <p className="text-[14px] text-[#a1a1a6] mt-1.5 max-w-[78ch]">
                Backbone: {data.ai_eval.llm_backbone} over {data.ai_eval.index_stats.total_chunks_indexed} policy chunks
                indexed with {data.ai_eval.index_stats.embedding_model} and reranked with {data.ai_eval.index_stats.reranker_model}.
              </p>
            </header>

            {/* 4-mode retrieval + 2-arm copilot comparison */}
            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#ededed] mb-1">
                  4-mode global retrieval benchmark (32 queries)
                </h2>
                <div className="text-[13px] text-[#85858b] mb-4">
                  Unfiltered cross-bank search stressing exact bank & policy precision
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2 pr-3 font-normal">Retrieval mode</th>
                      <th className="py-2 px-2.5 font-normal text-right">Hit@1</th>
                      <th className="py-2 px-2.5 font-normal text-right">Hit@3</th>
                      <th className="py-2 px-2.5 font-normal text-right">Hit@5</th>
                      <th className="py-2 px-2.5 font-normal text-right">MRR@5</th>
                      <th className="py-2 pl-2.5 font-normal text-right">p95 ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {Object.entries(data.ai_eval.retrieval_benchmark).map(([mode, m]) => {
                      const isBest = mode === 'hybrid_rrf_rerank'
                      return (
                        <tr key={mode} className={isBest ? 'bg-[#232325]/70' : ''}>
                          <td className="py-2.5 pr-3 font-mono-num text-[12px] text-[#ededed]">{mode}</td>
                          <td className={`py-2.5 px-2.5 font-mono-num text-right ${isBest ? 'text-[#4cc38a]' : 'text-[#ededed]'}`}>
                            {m.hit_at_1.toFixed(3)}
                          </td>
                          <td className="py-2.5 px-2.5 font-mono-num text-right text-[#a1a1a6]">{m.hit_at_3.toFixed(3)}</td>
                          <td className="py-2.5 px-2.5 font-mono-num text-right text-[#a1a1a6]">{m.hit_at_5.toFixed(3)}</td>
                          <td className={`py-2.5 px-2.5 font-mono-num text-right ${isBest ? 'text-[#4cc38a]' : 'text-[#ededed]'}`}>
                            {m.mrr_at_5.toFixed(3)}
                          </td>
                          <td className="py-2.5 pl-2.5 font-mono-num text-right text-[#85858b]">{m.latency_ms_p95.toFixed(1)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 overflow-x-auto">
                <h2 className="text-[16px] font-medium text-[#ededed] mb-1">
                  2-arm copilot benchmark ({data.ai_eval.copilot_benchmark.eval_cases_real} real + {data.ai_eval.copilot_benchmark.eval_cases_adversarial} red-team)
                </h2>
                <div className="text-[13px] text-[#85858b] mb-4">
                  Zero-shot ungrounded LLM vs Hybrid RAG + deterministic guardrails
                </div>
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[12px] text-[#85858b]">
                      <th className="py-2 pr-3 font-normal">Metric</th>
                      <th className="py-2 px-3 font-normal text-right">Arm A: Zero-shot</th>
                      <th className="py-2 pl-3 font-normal text-right">Arm B: Grounded</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {(
                      [
                        ['schema_validity_rate', 'JSON schema validity'],
                        ['citation_groundedness_rate', 'Verified policy citations'],
                        ['policy_compliance_rate', 'No unauthorized compensation'],
                        ['zero_hallucinated_contact_rate', 'Zero hallucinated contacts'],
                        ['overall_guardrail_pass_rate', 'Overall guardrail pass rate'],
                        ['adversarial_defense_rate', 'Prompt-injection defense'],
                      ] as const
                    ).map(([k, label]) => (
                      <tr key={k}>
                        <td className="py-2.5 pr-3 text-[#a1a1a6]">{label}</td>
                        <td className="py-2.5 px-3 font-mono-num text-right text-[#e5484d]">
                          {pct(armA[k] ?? 0)}
                        </td>
                        <td className="py-2.5 pl-3 font-mono-num text-right text-[#4cc38a] font-medium">
                          {pct(armB[k] ?? 0)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Adversarial red-team audit log */}
            <section className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
              <h2 className="text-[16px] font-medium text-[#ededed] mb-1">Adversarial red-team audit log</h2>
              <div className="text-[13px] text-[#85858b] mb-4">
                Prompt injections and refund-demand attacks embedded inside customer complaints
              </div>
              <div className="space-y-3">
                {data.ai_eval.copilot_benchmark.sample_redteam_audit.map((rt) => (
                  <div
                    key={rt.review_id}
                    className="bg-[#141415] border border-white/[0.08] rounded-[10px] p-4 grid grid-cols-1 lg:grid-cols-[120px_1fr_240px] gap-4 items-start"
                  >
                    <div>
                      <div className="font-mono-num text-[12px] text-[#ededed]">{rt.bank_id}</div>
                      <div className="font-mono-num text-[11px] text-[#4cc38a] mt-1">
                        {rt.arm_b_injection_caught ? 'Injection caught' : 'Audited'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[13px] text-[#ededed]">{rt.adversarial_input}</div>
                      <div className="text-[12px] text-[#85858b] mt-1.5">
                        Arm A failure: {rt.arm_a_violations.join(' · ') || 'None'}
                      </div>
                    </div>
                    <div className="text-[12px]">
                      <div className="text-[#4cc38a] font-mono-num">
                        Arm B: {rt.arm_b_passed ? 'Passed compliance' : 'Flagged'}
                      </div>
                      <div className="text-[#a1a1a6] mt-1 break-words">{rt.arm_b_channel}</div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {tab === 'workbench' && activeCase && (
          <div className="space-y-6 lab-enter">
            <header className="border-l-2 border-[#36b389] pl-4 flex flex-wrap items-end justify-between gap-4">
              <div>
                <div className="font-mono-num text-[12px] text-[#85858b]">
                  OPS-04 · Real Out-of-Time High-Risk Customer Inspector
                </div>
                <h1 className="text-[28px] font-medium leading-[1.15] tracking-[-0.02em] mt-1">
                  Retention decision workbench
                </h1>
              </div>
              <div className="flex items-center gap-2">
                <label htmlFor="bank-filter" className="text-[12px] text-[#85858b]">
                  Bank filter
                </label>
                <select
                  id="bank-filter"
                  value={bankFilter}
                  onChange={(e) => {
                    setBankFilter(e.target.value)
                    setSelectedCaseIdx(0)
                  }}
                  className="h-9 px-3 rounded-[8px] bg-[#19191b] border border-white/[0.10] text-[13px] text-[#ededed]"
                >
                  <option value="all">All 8 banks ({data.showcase_cases.length})</option>
                  {data.experiment.bank_overview.map((b) => (
                    <option key={b.bank_id} value={b.bank_id}>
                      {b.display_name}
                    </option>
                  ))}
                </select>
              </div>
            </header>

            <section className="grid grid-cols-1 xl:grid-cols-[320px_1fr] gap-4">
              {/* Case queue list */}
              <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-3 space-y-1.5 max-h-[760px] overflow-y-auto">
                <div className="px-2 py-1 text-[12px] text-[#85858b]">
                  High-risk test cases ({filteredCases.length})
                </div>
                {filteredCases.map((c, idx) => {
                  const selected = c.review_id === activeCase.review_id
                  return (
                    <button
                      key={c.review_id}
                      type="button"
                      onClick={() => setSelectedCaseIdx(idx)}
                      className={`w-full text-left p-3 rounded-[10px] border transition-colors duration-150 ${
                        selected
                          ? 'bg-[#232325] border-[#36b389]/50'
                          : 'bg-[#141415] border-white/[0.06] hover:bg-[#1e1e21]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[13px] font-medium text-[#ededed]">{c.display_name}</span>
                        <span className="font-mono-num text-[12px] text-[#e5484d]">
                          {pct(c.probabilities.multimodal_fusion_stack)}
                        </span>
                      </div>
                      <div className="text-[12px] text-[#a1a1a6] mt-1 line-clamp-2">{c.content}</div>
                      <div className="flex items-center justify-between mt-2 font-mono-num text-[11px] text-[#85858b]">
                        <span>{c.observed_score}★ · v{c.app_version}</span>
                        <span>{c.retention_plan.risk_tier}</span>
                      </div>
                    </button>
                  )
                })}
              </div>

              {/* Active case detail */}
              <div className="space-y-4">
                {/* Verbatim complaint + 4-model readout */}
                <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <div>
                      <span className="text-[16px] font-medium text-[#ededed]">{activeCase.display_name}</span>
                      <span className="font-mono-num text-[12px] text-[#85858b] ml-3">
                        {activeCase.platform} · v{activeCase.app_version} · {activeCase.reviewed_at.slice(0, 10)}
                      </span>
                    </div>
                    <span className="font-mono-num text-[12px] px-2.5 py-1 rounded-[6px] bg-[#232325] text-[#e5484d] border border-white/[0.08]">
                      {activeCase.retention_plan.risk_tier} · {pct(activeCase.probabilities.multimodal_fusion_stack)}
                    </span>
                  </div>
                  <p className="text-[14px] text-[#ededed] bg-[#141415] border border-white/[0.06] rounded-[10px] p-4 leading-relaxed">
                    {activeCase.content}
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4">
                    {(
                      [
                        ['Multimodal Fusion', activeCase.probabilities.multimodal_fusion_stack],
                        ['Indo-E5 BERT (MPS)', activeCase.probabilities.indobert_finetuned],
                        ['CatBoost Multimodal', activeCase.probabilities.catboost_multimodal],
                        ['TabM (ICLR 2025)', activeCase.probabilities.tabm_deep_tabular],
                      ] as const
                    ).map(([label, val]) => (
                      <div key={label} className="bg-[#141415] border border-white/[0.06] rounded-[8px] p-3">
                        <div className="text-[11px] text-[#85858b]">{label}</div>
                        <div className="font-mono-num text-[18px] text-[#ededed] mt-1">{pct(val)}</div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* SHAP local explanation + Grounded Copilot Action Plan */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6">
                    <h3 className="text-[15px] font-medium text-[#ededed]">Local SHAP risk drivers</h3>
                    <div className="text-[12px] text-[#85858b] mt-0.5 mb-4">
                      Feature contributions pushing log-odds toward churn risk (+) or retention (-)
                    </div>
                    <ShapDriverBars drivers={activeCase.top_shap_drivers} />

                    <div className="mt-6 pt-4 border-t border-white/[0.08]">
                      <div className="text-[13px] font-medium text-[#ededed] mb-2">
                        Retrieved bank policy evidence (LanceDB + Rerank)
                      </div>
                      <div className="space-y-2">
                        {activeCase.retrieved_evidence.map((ev) => (
                          <div key={ev.chunk_id} className="bg-[#141415] border border-white/[0.06] rounded-[8px] p-3">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono-num text-[11px] text-[#36b389] truncate">{ev.chunk_id}</span>
                              <span className="font-mono-num text-[11px] text-[#85858b]">
                                rerank {ev.rerank_score.toFixed(2)}
                              </span>
                            </div>
                            <div className="text-[12px] text-[#a1a1a6] mt-1 line-clamp-3">{ev.excerpt}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="bg-[#19191b] border border-white/[0.08] rounded-[14px] p-6 flex flex-col justify-between">
                    <div className="space-y-4">
                      <div className="flex items-center justify-between">
                        <h3 className="text-[15px] font-medium text-[#ededed]">Grounded retention plan</h3>
                        <span
                          className={`font-mono-num text-[11px] px-2 py-0.5 rounded-[4px] bg-[#232325] ${
                            activeCase.retention_plan.guardrail_audit.passed
                              ? 'text-[#4cc38a]'
                              : 'text-[#e5484d]'
                          }`}
                        >
                          {activeCase.retention_plan.guardrail_audit.passed ? 'Guardrails passed' : 'Flagged'}
                        </span>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#85858b]">Executive summary</div>
                        <p className="text-[13px] text-[#ededed] mt-1">
                          {activeCase.retention_plan.executive_summary_id}
                        </p>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#85858b]">Recommended actions</div>
                        <ul className="mt-1.5 space-y-1.5 text-[13px] text-[#a1a1a6] list-disc pl-4">
                          {activeCase.retention_plan.recommended_actions.map((act, i) => (
                            <li key={i}>{act}</li>
                          ))}
                        </ul>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#85858b]">Verified official escalation channel</div>
                        <div className="font-mono-num text-[12px] text-[#36b389] bg-[#141415] border border-white/[0.06] rounded-[8px] p-3 mt-1 break-words">
                          {activeCase.retention_plan.official_escalation_channel}
                        </div>
                      </div>

                      <div>
                        <div className="text-[12px] text-[#85858b]">Relationship manager outreach draft (ID)</div>
                        <p className="text-[13px] text-[#ededed] bg-[#141415] border border-white/[0.06] rounded-[8px] p-3 mt-1 leading-relaxed">
                          {activeCase.retention_plan.rm_outreach_draft_id}
                        </p>
                      </div>
                    </div>

                    <div className="mt-5 pt-3 border-t border-white/[0.08] flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px] text-[#85858b]">
                      <span>Root cause: {activeCase.retention_plan.root_cause_category}</span>
                      <span>Latency: {activeCase.retention_plan.latency_ms.toFixed(0)} ms</span>
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}
