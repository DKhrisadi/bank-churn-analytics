import React from 'react'
import type { ModelReport } from '../types'

const MODEL_LABELS: Record<string, string> = {
  multimodal_fusion_stack: 'Multimodal Fusion',
  indobert_finetuned: 'Indo-E5 BERT (MPS)',
  catboost_multimodal: 'CatBoost Multimodal',
  tabm_deep_tabular: 'TabM (ICLR 2025)',
  tfidf_logreg_baseline: 'TF-IDF LogReg',
  catboost_tabular_only: 'CatBoost Tabular Only',
}

export function formatModelName(key: string): string {
  return MODEL_LABELS[key] ?? key
}

export function formatIdrCompact(val: number): string {
  const sign = val < 0 ? '-' : ''
  const abs = Math.abs(val)
  if (abs >= 1_000_000_000) return `${sign}Rp ${(abs / 1_000_000_000).toFixed(2)}B`
  if (abs >= 1_000_000) return `${sign}Rp ${(abs / 1_000_000).toFixed(1)}M`
  if (abs >= 1_000) return `${sign}Rp ${(abs / 1_000).toFixed(0)}K`
  return `${sign}Rp ${Math.round(abs)}`
}

interface ArenaChartProps {
  models: ModelReport[];
  metric: 'pr_auc' | 'roc_auc' | 'brier_calibrated' | 'net_profit_idr';
}

export const ModelArenaChart: React.FC<ArenaChartProps> = ({ models, metric }) => {
  const sorted = [...models].sort((a, b) => {
    const va = metric === 'net_profit_idr'
      ? a.test_metrics.economics_at_opt_threshold.net_profit_idr
      : a.test_metrics[metric]
    const vb = metric === 'net_profit_idr'
      ? b.test_metrics.economics_at_opt_threshold.net_profit_idr
      : b.test_metrics[metric]
    return metric === 'brier_calibrated' ? va - vb : vb - va
  })

  const values = sorted.map((m) =>
    metric === 'net_profit_idr'
      ? m.test_metrics.economics_at_opt_threshold.net_profit_idr
      : m.test_metrics[metric]
  )
  const maxVal = Math.max(...values.map((v) => Math.abs(v)), 0.001)
  const leadKey = sorted[0]?.name

  return (
    <div className="space-y-3">
      {sorted.map((m, idx) => {
        const val = values[idx]
        const widthPct = Math.max(4, (Math.max(0, val) / maxVal) * 100)
        const isLead = m.name === leadKey
        const formatted =
          metric === 'net_profit_idr'
            ? formatIdrCompact(val)
            : val.toFixed(4)

        return (
          <div key={m.name} className="grid grid-cols-[176px_1fr_92px] items-center gap-4 h-9">
            <div className="truncate">
              <div className={`text-[13px] ${isLead ? 'text-[#ededed] font-medium' : 'text-[#a1a1a6]'}`}>
                {formatModelName(m.name)}
              </div>
              <div className="text-[11px] text-[#85858b] truncate">{m.family}</div>
            </div>
            <div className="h-2.5 bg-[#232325] rounded-[4px] overflow-hidden">
              <div
                className="h-full rounded-[4px] transition-[transform,opacity] duration-300"
                style={{
                  width: `${widthPct}%`,
                  backgroundColor: isLead ? '#36b389' : idx <= 2 ? '#52525b' : '#3a3a40',
                }}
              />
            </div>
            <div
              className={`font-mono-num text-[13px] text-right ${
                isLead ? 'text-[#4cc38a] font-medium' : 'text-[#ededed]'
              }`}
            >
              {formatted}
            </div>
          </div>
        )
      })}
    </div>
  )
}

interface CalibrationPlotProps {
  models: ModelReport[];
}

export const CalibrationReliabilitySvg: React.FC<CalibrationPlotProps> = ({ models }) => {
  const tracked = ['multimodal_fusion_stack', 'catboost_multimodal', 'tabm_deep_tabular', 'indobert_finetuned']
  const colors: Record<string, string> = {
    multimodal_fusion_stack: '#36b389',
    indobert_finetuned: '#d4a359',
    catboost_multimodal: '#8e96a8',
    tabm_deep_tabular: '#5e6472',
  }
  const W = 440
  const H = 260
  const pad = { top: 16, right: 16, bottom: 36, left: 44 }
  const pw = W - pad.left - pad.right
  const ph = H - pad.top - pad.bottom

  const sx = (v: number) => pad.left + v * pw
  const sy = (v: number) => pad.top + (1 - v) * ph

  const selected = models.filter((m) => tracked.includes(m.name))

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label="Calibration reliability plot">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={sy(t)}
              x2={W - pad.right}
              y2={sy(t)}
              stroke="rgba(237,237,237,0.07)"
              strokeWidth={1}
            />
            <text
              x={pad.left - 8}
              y={sy(t) + 4}
              textAnchor="end"
              fill="#85858b"
              fontSize="11"
              fontFamily="IBM Plex Mono, monospace"
            >
              {t.toFixed(2)}
            </text>
            <text
              x={sx(t)}
              y={H - 12}
              textAnchor="middle"
              fill="#85858b"
              fontSize="11"
              fontFamily="IBM Plex Mono, monospace"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        <line
          x1={sx(0)}
          y1={sy(0)}
          x2={sx(1)}
          y2={sy(1)}
          stroke="rgba(237,237,237,0.22)"
          strokeDasharray="4 4"
          strokeWidth={1}
        />
        {selected.map((m) => {
          const bins = m.test_metrics.calibration_bins
          if (!bins.length) return null
          const d = bins
            .map((b, i) => `${i === 0 ? 'M' : 'L'} ${sx(b.mean_pred).toFixed(1)} ${sy(b.observed_rate).toFixed(1)}`)
            .join(' ')
          const stroke = colors[m.name] ?? '#85858b'
          const isLead = m.name === 'multimodal_fusion_stack'
          return (
            <g key={m.name}>
              <path d={d} fill="none" stroke={stroke} strokeWidth={isLead ? 2.2 : 1.4} />
              {bins.map((b) => (
                <circle
                  key={b.bin}
                  cx={sx(b.mean_pred)}
                  cy={sy(b.observed_rate)}
                  r={isLead ? 3 : 2.2}
                  fill={stroke}
                />
              ))}
            </g>
          )
        })}
      </svg>
      <div className="flex flex-wrap gap-4 mt-3 text-[12px] text-[#a1a1a6]">
        {selected.map((m) => (
          <div key={m.name} className="flex items-center gap-2">
            <span
              className="w-2.5 h-2.5 rounded-[2px] inline-block"
              style={{ backgroundColor: colors[m.name] ?? '#85858b' }}
            />
            <span>{formatModelName(m.name)}</span>
            <span className="font-mono-num text-[#85858b]">
              ECE {m.test_metrics.ece_calibrated.toFixed(4)}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

interface ShapWaterfallProps {
  drivers: Array<{ feature: string; shap_value: number; feature_value: number | string }>;
}

export const ShapDriverBars: React.FC<ShapWaterfallProps> = ({ drivers }) => {
  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap_value)), 0.01)
  return (
    <div className="space-y-2.5">
      {drivers.map((d) => {
        const pct = Math.max(4, (Math.abs(d.shap_value) / maxAbs) * 100)
        const pushesRisk = d.shap_value >= 0
        return (
          <div key={d.feature} className="grid grid-cols-[190px_1fr_72px] items-center gap-3 h-7">
            <div className="font-mono-num text-[12px] text-[#a1a1a6] truncate" title={d.feature}>
              {d.feature}
            </div>
            <div className="h-2 bg-[#232325] rounded-[4px] overflow-hidden">
              <div
                className="h-full rounded-[4px]"
                style={{
                  width: `${pct}%`,
                  backgroundColor: pushesRisk ? '#e5484d' : '#4cc38a',
                }}
              />
            </div>
            <div
              className={`font-mono-num text-[12px] text-right ${
                pushesRisk ? 'text-[#e5484d]' : 'text-[#4cc38a]'
              }`}
            >
              {d.shap_value >= 0 ? '+' : ''}
              {d.shap_value.toFixed(3)}
            </div>
          </div>
        )
      })}
    </div>
  )
}
