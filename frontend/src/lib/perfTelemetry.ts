export interface PerfMetricEntry {
  name: string;
  durationMs: number;
  detail?: Record<string, string | number | boolean>;
  ts: number;
}

const MAX_METRICS = 100;
const metricBuffer: PerfMetricEntry[] = [];

export function recordPerfMetric(
  name: string,
  durationMs: number,
  detail?: Record<string, string | number | boolean>
): void {
  const entry: PerfMetricEntry = {
    name,
    durationMs: Math.round(durationMs * 100) / 100,
    detail,
    ts: Date.now(),
  };
  metricBuffer.push(entry);
  if (metricBuffer.length > MAX_METRICS) {
    metricBuffer.shift();
  }
  if (typeof window !== "undefined") {
    try {
      (window as any).__ragvionPerf = {
        metrics: metricBuffer,
        latestByName: getLatestMetricsByName(),
      };
    } catch {}
  }
}

export function getLatestMetricsByName(): Record<string, PerfMetricEntry> {
  const map: Record<string, PerfMetricEntry> = {};
  for (const m of metricBuffer) {
    map[m.name] = m;
  }
  return map;
}

export function getRagvionPerfSnapshot(): PerfMetricEntry[] {
  return [...metricBuffer];
}
