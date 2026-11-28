import { useEffect, useMemo, useState } from 'react';
import type { Experiment } from '../experiments';
import { cancel, runSim } from './simClient';
import { MetricTable, StallBars, TimeBars, Timelines, type Slot } from './Results';

export function ExperimentView({ exp }: { exp: Experiment }) {
  const labels = useMemo(() => exp.runs().map((r) => r.label), [exp]);
  const [results, setResults] = useState<Slot[]>([]);

  useEffect(() => {
    let alive = true;
    setResults(labels.map(() => null));
    (async () => {
      for (let i = 0; i < labels.length; i++) {
        let r: Slot;
        try { r = await runSim({ kind: 'experiment', id: exp.id, index: i }); } catch (e) { r = e as Error; }
        if (!alive) return;
        setResults((prev) => prev.map((x, j) => (j === i ? r : x)));
      }
    })();
    return () => { alive = false; cancel(); };
  }, [exp, labels]);

  const done = results.length > 0 && results.every((r) => r !== null);
  return (
    <article className="exp">
      <h2>{exp.title}</h2>
      <p className="question">{exp.question}</p>
      <p>{exp.explain}</p>
      <TimeBars labels={labels} results={results} by={exp.metrics[0] === 'time' ? 'time' : 'cycles'} />
      <MetricTable labels={labels} results={results} metrics={exp.metrics} />
      {done && <div className="takeaway"><strong>Takeaway.</strong> {exp.takeaway}</div>}
      <StallBars labels={labels} results={results} />
      <Timelines labels={labels} results={results} />
    </article>
  );
}
