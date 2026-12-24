import type { GradeLabel, TrainingHistory } from '../types/areca';

interface ClassBarDatum {
  label: string;
  count: number;
  target: number;
  trained: boolean;
}

export function ClassDistributionChart({ data }: { data: ClassBarDatum[] }) {
  const maxVal = Math.max(50, ...data.map((d) => d.count), ...data.map((d) => d.target));

  return (
    <div className="space-y-4">
      {data.map((item) => {
        const pct = Math.min(100, (item.count / maxVal) * 100);
        const targetPct = Math.min(100, (item.target / maxVal) * 100);
        return (
          <div key={item.label} className="space-y-1.5">
            <div className="flex items-baseline justify-between gap-4 text-sm">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-semibold text-[#111C14] whitespace-nowrap">{item.label}</span>
                <span className="text-xs text-[#55695A] whitespace-nowrap">
                  · {item.trained ? 'Trained' : 'NOT TRAINED'}
                </span>
              </div>
              <span className="font-mono-tabular text-xs text-[#314436] whitespace-nowrap">
                {item.count} / {item.target} recommended
              </span>
            </div>
            <div className="relative h-3 w-full rounded bg-[#EDF2ED] overflow-hidden">
              <div
                className={`h-full rounded transition-all duration-300 ${
                  item.count === 0
                    ? 'bg-transparent'
                    : item.trained
                    ? 'bg-[#14532D]'
                    : 'bg-[#D97706]'
                }`}
                style={{ width: `${pct}%` }}
              />
              <div
                className="absolute top-0 bottom-0 w-px bg-[#14532D]/40"
                style={{ left: `${targetPct}%` }}
                title={`Recommended target: ${item.target} images`}
              />
            </div>
          </div>
        );
      })}
      <div className="pt-2 flex flex-wrap items-center gap-5 text-xs text-[#55695A] border-t border-[#E6ECE6]">
        <span className="flex items-center gap-2">
          <span className="inline-block w-3 h-2.5 rounded-xs bg-[#14532D]" />
          Sufficient for training (&ge;30)
        </span>
        <span className="flex items-center gap-2">
          <span className="inline-block w-3 h-2.5 rounded-xs bg-[#D97706]" />
          Insufficient sample count (&lt;30)
        </span>
        <span className="flex items-center gap-2">
          <span className="inline-block w-px h-3 bg-[#14532D]/60" />
          Recommended baseline (50 images)
        </span>
      </div>
    </div>
  );
}

interface MetricLineChartProps {
  title: string;
  trainSeries: number[];
  valSeries: number[];
  trainLabel: string;
  valLabel: string;
  yDomain?: [number, number];
  formatY?: (v: number) => string;
}

export function MetricLineChart({
  title,
  trainSeries,
  valSeries,
  trainLabel,
  valLabel,
  yDomain,
  formatY = (v) => v.toFixed(2),
}: MetricLineChartProps) {
  if (trainSeries.length === 0) {
    return (
      <div className="border border-[#DDE5DE] rounded-xl bg-white p-6">
        <h3 className="text-base font-semibold text-[#111C14]">{title}</h3>
        <div className="mt-6 h-48 rounded-lg bg-[#F4F7F4] border border-dashed border-[#CBD7CC] flex flex-col items-center justify-center text-center px-6">
          <p className="text-sm font-medium text-[#2A3B2E]">No training curve recorded yet</p>
          <p className="mt-1 text-xs text-[#55695A] max-w-sm">
            Epoch curves appear only after running real MobileNetV2 training on a sufficient labelled dataset.
          </p>
        </div>
      </div>
    );
  }

  const W = 520;
  const H = 220;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;

  const allVals = [...trainSeries, ...valSeries];
  const minY = yDomain ? yDomain[0] : Math.min(0, ...allVals);
  const maxY = yDomain ? yDomain[1] : Math.max(1, ...allVals) * 1.05;
  const spanY = Math.max(0.0001, maxY - minY);
  const n = Math.max(1, trainSeries.length - 1);

  const toPoints = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = padL + (arr.length === 1 ? innerW / 2 : (i / n) * innerW);
        const y = padT + innerH - ((v - minY) / spanY) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="border border-[#DDE5DE] rounded-xl bg-white p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <h3 className="text-base font-semibold text-[#111C14]">{title}</h3>
        <div className="flex items-center gap-4 text-xs text-[#475A4C]">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-[#14532D]" />
            {trainLabel}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-[#D97706]" />
            {valLabel}
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-56 overflow-visible">
        {ticks.map((t) => {
          const val = minY + t * spanY;
          const y = padT + innerH - t * innerH;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#E6ECE6" strokeWidth="1" />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-[#55695A] text-[10px] font-mono-tabular"
              >
                {formatY(val)}
              </text>
            </g>
          );
        })}

        <polyline
          fill="none"
          stroke="#14532D"
          strokeWidth="2.2"
          strokeLinejoin="round"
          points={toPoints(trainSeries)}
        />
        <polyline
          fill="none"
          stroke="#D97706"
          strokeWidth="2.2"
          strokeDasharray="5 3"
          strokeLinejoin="round"
          points={toPoints(valSeries)}
        />

        <text
          x={padL + innerW / 2}
          y={H - 4}
          textAnchor="middle"
          className="fill-[#55695A] text-[10px]"
        >
          Epoch (1 – {trainSeries.length})
        </text>
      </svg>
    </div>
  );
}

export function ConfusionMatrixGrid({
  labels,
  matrix,
}: {
  labels: GradeLabel[];
  matrix: number[][];
}) {
  if (!labels.length || !matrix.length) {
    return (
      <div className="h-44 rounded-lg bg-[#F4F7F4] border border-dashed border-[#CBD7CC] flex flex-col items-center justify-center text-center px-6">
        <p className="text-sm font-medium text-[#2A3B2E]">Confusion matrix unavailable</p>
        <p className="mt-1 text-xs text-[#55695A] max-w-md">
          Generated exclusively from the held-out test set after training completes. Training accuracy is never substituted for test evaluation.
        </p>
      </div>
    );
  }

  const maxCell = Math.max(1, ...matrix.flat());

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        <thead>
          <tr>
            <th className="p-2.5 text-left font-medium text-[#55695A] border-b border-[#DDE5DE]">
              Actual \ Predicted
            </th>
            {labels.map((lbl) => (
              <th
                key={lbl}
                className="p-2.5 text-right font-semibold text-[#111C14] border-b border-[#DDE5DE] whitespace-nowrap"
              >
                {lbl}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((rowLbl, rIdx) => (
            <tr key={rowLbl} className="border-b border-[#EDF2ED] last:border-b-0">
              <td className="p-2.5 font-semibold text-[#111C14] whitespace-nowrap">{rowLbl}</td>
              {labels.map((colLbl, cIdx) => {
                const count = matrix[rIdx]?.[cIdx] ?? 0;
                const intensity = count / maxCell;
                const isDiag = rIdx === cIdx;
                return (
                  <td
                    key={colLbl}
                    className="p-2.5 text-right font-mono-tabular font-medium"
                    style={{
                      backgroundColor: isDiag
                        ? `rgba(20, 83, 45, ${0.08 + intensity * 0.25})`
                        : count > 0
                        ? `rgba(217, 119, 6, ${0.08 + intensity * 0.2})`
                        : 'transparent',
                      color: '#111C14',
                    }}
                  >
                    {count}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
