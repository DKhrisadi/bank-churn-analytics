import React, { useState } from 'react'
import type { ModelReport } from '../types'

const MODEL_LABELS: Record<string, string> = {
  multimodal_fusion_stack: 'Fusion',
  indobert_finetuned: 'Indo-E5',
  catboost_multimodal: 'CatBoost',
  tabm_deep_tabular: 'TabM',
  tfidf_logreg_baseline: 'TF-IDF',
  catboost_tabular_only: 'Tabular',
}

const MODEL_FULL_LABELS: Record<string, string> = {
  multimodal_fusion_stack: 'Multimodal Fusion',
  indobert_finetuned: 'Indo-E5 BERT (MPS)',
  catboost_multimodal: 'CatBoost Multimodal',
  tabm_deep_tabular: 'TabM (ICLR 2025)',
  tfidf_logreg_baseline: 'TF-IDF LogReg',
  catboost_tabular_only: 'CatBoost Tabular Only',
}

export function formatModelName(key: string): string {
  return MODEL_FULL_LABELS[key] ?? key
}

export function formatShortModelName(key: string): string {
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

export interface StackedColumnDatum {
  id: string;
  label: string;
  sublabel: string;
  primaryVal: number;
  secondaryVal: number;
  primaryDisplay: string;
  secondaryDisplay: string;
}

interface HatchedColumnChartProps {
  items: StackedColumnDatum[];
  minScale?: number;
  maxScale: number;
  yTicks: number[];
  formatYTick: (v: number) => string;
  defaultActiveId?: string;
}

/**
 * Interactive segmented hatched vertical column chart modeled on the frosted lavender reference.
 * Lower block = primary metric (e.g., PR-AUC or Churn Risk); upper cap = secondary metric headroom.
 */
export const HatchedColumnChart: React.FC<HatchedColumnChartProps> = ({
  items,
  minScale = 0,
  maxScale,
  yTicks,
  formatYTick,
  defaultActiveId,
}) => {
  const [activeId, setActiveId] = useState<string>(defaultActiveId ?? items[0]?.id ?? '')
  const activeItem = items.find((i) => i.id === activeId) ?? items[0]

  const W = 720
  const H = 264
  const pad = { top: 46, right: 16, bottom: 32, left: 48 }
  const chartW = W - pad.left - pad.right
  const chartH = H - pad.top - pad.bottom

  const slotW = chartW / Math.max(items.length, 1)
  const barW = Math.min(54, slotW * 0.64)

  const span = Math.max(maxScale - minScale, 0.001)
  const sy = (v: number) => {
    const clamped = Math.max(minScale, Math.min(maxScale, v))
    return pad.top + chartH * (1 - (clamped - minScale) / span)
  }

  return (
    <div className="relative select-none">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Segmented hatched column benchmark chart"
      >
        <defs>
          <pattern id="hatchSoft" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <rect width="8" height="8" fill="#e6e3fa" />
            <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(255,255,255,0.55)" strokeWidth="2.6" />
          </pattern>
          <pattern id="hatchSoftCap" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <rect width="8" height="8" fill="#dcd7f6" />
            <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(255,255,255,0.42)" strokeWidth="2.4" />
          </pattern>
          <pattern id="hatchActive" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <rect width="8" height="8" fill="#9a87ec" />
            <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(255,255,255,0.18)" strokeWidth="2.5" />
          </pattern>
          <pattern id="hatchActiveCap" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <rect width="8" height="8" fill="#735cd8" />
            <line x1="0" y1="0" x2="0" y2="8" stroke="rgba(255,255,255,0.18)" strokeWidth="2.4" />
          </pattern>
          <filter id="pillShadow" x="-25%" y="-25%" width="150%" height="160%">
            <feDropShadow dx="0" dy="6" stdDeviation="6" floodColor="#181c34" floodOpacity="0.09" />
          </filter>
        </defs>

        {/* Horizontal grid lines + y labels */}
        {yTicks.map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={sy(t)}
              x2={W - pad.right}
              y2={sy(t)}
              stroke="rgba(20, 21, 26, 0.05)"
              strokeWidth={1}
            />
            <text
              x={pad.left - 10}
              y={sy(t) + 4}
              textAnchor="end"
              fill="#8c909e"
              fontSize="11"
              fontFamily="Plus Jakarta Sans, sans-serif"
            >
              {formatYTick(t)}
            </text>
          </g>
        ))}

        {/* Columns */}
        {items.map((item, idx) => {
          const cx = pad.left + slotW * idx + slotW / 2
          const x = cx - barW / 2
          const isActive = item.id === activeItem?.id

          const baseTop = sy(item.primaryVal)
          const baseBottom = sy(minScale)
          const baseH = Math.max(14, baseBottom - baseTop)

          const capTop = sy(Math.max(item.secondaryVal, item.primaryVal))
          const capGap = 5
          const capBottom = baseTop - capGap
          const capH = Math.max(16, capBottom - capTop)

          return (
            <g
              key={item.id}
              onMouseEnter={() => setActiveId(item.id)}
              onClick={() => setActiveId(item.id)}
              className="cursor-pointer"
            >
              {/* Transparent hit target */}
              <rect
                x={pad.left + slotW * idx}
                y={pad.top}
                width={slotW}
                height={chartH + 24}
                fill="transparent"
              />

              {/* Lower main segment */}
              <rect
                x={x}
                y={baseTop}
                width={barW}
                height={baseH}
                rx={10}
                fill={isActive ? 'url(#hatchActive)' : 'url(#hatchSoft)'}
              />

              {/* Upper cap segment */}
              <rect
                x={x}
                y={Math.min(capTop, capBottom - capH)}
                width={barW}
                height={capH}
                rx={9}
                fill={isActive ? 'url(#hatchActiveCap)' : 'url(#hatchSoftCap)'}
              />

              {/* Active dot + floating crisp white dual-value pill */}
              {isActive && (
                <g>
                  <circle
                    cx={cx}
                    cy={Math.min(capTop, capBottom - capH)}
                    r={4}
                    fill="#735cd8"
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                  {(() => {
                    const tipW = 104
                    const tipH = 44
                    const tipX = Math.max(pad.left, Math.min(W - pad.right - tipW, cx - tipW / 2))
                    const tipY = Math.max(2, Math.min(capTop, capBottom - capH) - tipH - 10)
                    return (
                      <g filter="url(#pillShadow)">
                        <rect x={tipX} y={tipY} width={tipW} height={tipH} rx={12} fill="#ffffff" />
                        <circle cx={tipX + 14} cy={tipY + 15} r={3} fill="#b5a6f5" />
                        <text
                          x={tipX + 23}
                          y={tipY + 19}
                          fill="#14151a"
                          fontSize="11.5"
                          fontWeight="500"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {item.secondaryDisplay}
                        </text>
                        <circle cx={tipX + 14} cy={tipY + 31} r={3} fill="#735cd8" />
                        <text
                          x={tipX + 23}
                          y={tipY + 35}
                          fill="#14151a"
                          fontSize="11.5"
                          fontWeight="500"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {item.primaryDisplay}
                        </text>
                      </g>
                    )
                  })()}
                </g>
              )}

              {/* X-axis label */}
              <text
                x={cx}
                y={H - 8}
                textAnchor="middle"
                fill={isActive ? '#14151a' : '#8c909e'}
                fontSize="11.5"
                fontWeight={isActive ? '500' : '400'}
                fontFamily="Plus Jakarta Sans, sans-serif"
              >
                {item.label}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

interface SegmentedArcGaugeProps {
  valuePct: number; // 0..100
  deltaText: string;
  caption: string;
}

/**
 * 20-segment radial pill arc gauge matching the reference's right-bottom card.
 */
export const SegmentedArcGauge: React.FC<SegmentedArcGaugeProps> = ({
  valuePct,
  deltaText,
  caption,
}) => {
  const totalTicks = 20
  const filledTicks = Math.round((Math.max(0, Math.min(100, valuePct)) / 100) * totalTicks)
  const cx = 150
  const cy = 136
  const rInner = 68
  const rOuter = 94

  // Position floating badge cleanly above the upper-left arc (clear of center readout & ticks)
  const badgeAngleDeg = 132
  const badgeRad = (badgeAngleDeg * Math.PI) / 180
  const pillCx = cx + Math.cos(badgeRad) * (rOuter + 24)
  const pillCy = cy - Math.sin(badgeRad) * (rOuter + 24)
  const pillW = 74
  const pillH = 26
  const pillX = pillCx - pillW / 2
  const pillY = pillCy - pillH / 2

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 300 164" className="w-full max-w-[280px] h-auto overflow-visible" role="img" aria-label={`${valuePct.toFixed(1)}% gauge`}>
        <defs>
          <filter id="gaugePillShadow" x="-25%" y="-25%" width="150%" height="160%">
            <feDropShadow dx="0" dy="4" stdDeviation="5" floodColor="#181c34" floodOpacity="0.08" />
          </filter>
        </defs>

        {Array.from({ length: totalTicks }).map((_, i) => {
          const angleDeg = 180 - (i / (totalTicks - 1)) * 180
          const rad = (angleDeg * Math.PI) / 180
          const x1 = cx + Math.cos(rad) * rInner
          const y1 = cy - Math.sin(rad) * rInner
          const x2 = cx + Math.cos(rad) * rOuter
          const y2 = cy - Math.sin(rad) * rOuter
          const isFilled = i < filledTicks
          const t = i / Math.max(filledTicks - 1, 1)
          const color = isFilled
            ? t > 0.65
              ? '#7c67e3'
              : t > 0.3
                ? '#9582eb'
                : '#afa0f2'
            : 'rgba(255, 255, 255, 0.92)'

          return (
            <line
              key={i}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke={color}
              strokeWidth={9}
              strokeLinecap="round"
            />
          )
        })}

        {/* Floating white marker pill cleanly perched above upper-left curve */}
        <g filter="url(#gaugePillShadow)">
          <rect x={pillX} y={pillY} width={pillW} height={pillH} rx={13} fill="#ffffff" />
          <circle cx={pillX + 14} cy={pillY + 13} r={3.2} fill="#7f6be6" />
          <text
            x={pillX + 23}
            y={pillY + 17}
            fill="#14151a"
            fontSize="11.5"
            fontWeight="500"
            fontFamily="IBM Plex Mono, monospace"
          >
            {valuePct.toFixed(1)}%
          </text>
        </g>

        {/* Center figure */}
        <text
          x={cx}
          y={cy - 10}
          textAnchor="middle"
          fill="#14151a"
          fontSize="30"
          fontWeight="600"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          {valuePct.toFixed(1)}%
        </text>
        <text
          x={cx}
          y={cy + 14}
          textAnchor="middle"
          fill="#7f8494"
          fontSize="12.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          {deltaText}
        </text>
      </svg>
      <p className="text-[12.5px] text-[#7f8494] text-center max-w-[240px] leading-[1.45] mt-1">
        {caption}
      </p>
    </div>
  )
}

interface CalibrationPlotProps {
  models: ModelReport[];
}

export const CalibrationReliabilitySvg: React.FC<CalibrationPlotProps> = ({ models }) => {
  const tracked = ['multimodal_fusion_stack', 'indobert_finetuned', 'tabm_deep_tabular', 'catboost_multimodal']
  const colors: Record<string, string> = {
    multimodal_fusion_stack: '#735cd8',
    indobert_finetuned: '#9f8ded',
    tabm_deep_tabular: '#52a61e',
    catboost_multimodal: '#8c909e',
  }
  const W = 440
  const H = 250
  const pad = { top: 16, right: 16, bottom: 34, left: 42 }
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
            <line x1={pad.left} y1={sy(t)} x2={W - pad.right} y2={sy(t)} stroke="rgba(20,21,26,0.06)" strokeWidth={1} />
            <text x={pad.left - 8} y={sy(t) + 4} textAnchor="end" fill="#8c909e" fontSize="11" fontFamily="IBM Plex Mono, monospace">
              {t.toFixed(2)}
            </text>
            <text x={sx(t)} y={H - 10} textAnchor="middle" fill="#8c909e" fontSize="11" fontFamily="IBM Plex Mono, monospace">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        <line
          x1={sx(0)}
          y1={sy(0)}
          x2={sx(1)}
          y2={sy(1)}
          stroke="rgba(20,21,26,0.22)"
          strokeDasharray="4 4"
          strokeWidth={1}
        />
        {selected.map((m) => {
          const bins = m.test_metrics.calibration_bins
          if (!bins.length) return null
          const d = bins
            .map((b, i) => `${i === 0 ? 'M' : 'L'} ${sx(b.mean_pred).toFixed(1)} ${sy(b.observed_rate).toFixed(1)}`)
            .join(' ')
          const stroke = colors[m.name] ?? '#8c909e'
          const isLead = m.name === 'multimodal_fusion_stack'
          return (
            <g key={m.name}>
              <path d={d} fill="none" stroke={stroke} strokeWidth={isLead ? 2.4 : 1.5} />
              {bins.map((b) => (
                <circle key={b.bin} cx={sx(b.mean_pred)} cy={sy(b.observed_rate)} r={isLead ? 3.2 : 2.3} fill={stroke} />
              ))}
            </g>
          )
        })}
      </svg>
      <div className="flex flex-wrap gap-4 mt-3 text-[12px] text-[#5e6270]">
        {selected.map((m) => (
          <div key={m.name} className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: colors[m.name] ?? '#8c909e' }} />
            <span>{formatShortModelName(m.name)}</span>
            <span className="font-mono-num text-[#8c909e]">ECE {m.test_metrics.ece_calibrated.toFixed(4)}</span>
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
        const pctW = Math.max(6, (Math.abs(d.shap_value) / maxAbs) * 100)
        const pushesRisk = d.shap_value >= 0
        return (
          <div key={d.feature} className="grid grid-cols-[175px_1fr_64px] items-center gap-3 h-7">
            <div className="font-mono-num text-[12px] text-[#5e6270] truncate" title={d.feature}>
              {d.feature}
            </div>
            <div className="h-2.5 bg-white/80 rounded-full overflow-hidden border border-black/[0.04]">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${pctW}%`,
                  backgroundColor: pushesRisk ? '#e05844' : '#7f6be6',
                }}
              />
            </div>
            <div
              className={`font-mono-num text-[12px] text-right font-medium ${
                pushesRisk ? 'text-[#d1432a]' : 'text-[#6b55d6]'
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
