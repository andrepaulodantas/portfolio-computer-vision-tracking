type FpsChartProps = {
  values: number[];
  label: string;
  color: string;
};

export function FpsChart({ values, label, color }: FpsChartProps) {
  const width = 320;
  const height = 88;
  const max = Math.max(1, ...values, 1);
  const points = values
    .map((value, index) => {
      const x = values.length <= 1 ? 0 : (index / (values.length - 1)) * width;
      const y = height - (value / max) * (height - 8) - 4;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div className="rounded-xl border border-white/10 bg-slate-950/60 p-3">
      <div className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.18em] text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-slate-200">
          {values.length ? values[values.length - 1].toFixed(1) : "0.0"}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-14 w-full">
        <polyline fill="none" stroke={color} strokeWidth="2.4" points={points} />
      </svg>
    </div>
  );
}
