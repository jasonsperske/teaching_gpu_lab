import { useState } from 'react';
import { EXPERIMENTS } from '../experiments';
import { ExperimentView } from './ExperimentView';
import { Playground } from './Playground';
import { Architecture } from './Architecture';
import { OpcodeExplorer } from './OpcodeExplorer';
import { OptimizeView } from './OptimizeView';

type View = 'exp' | 'opt' | 'play' | 'ops' | 'arch';

export function App() {
  const [view, setView] = useState<View>('exp');
  const [expId, setExpId] = useState(EXPERIMENTS[0].id);
  const exp = EXPERIMENTS.find((e) => e.id === expId)!;
  const tab = (v: View, label: string) => <button className={view === v ? 'on' : ''} onClick={() => setView(v)}>{label}</button>;
  return (
    <div className="app">
      <header>
        <h1>GPU Teaching Lab</h1>
        <p className="muted">A cycle-level GPU model you configure in JSX and program in TypeScript.</p>
        <nav className="tabs">
          {tab('exp', 'Experiments')}
          {tab('opt', 'Optimize')}
          {tab('play', 'Playground')}
          {tab('ops', 'Op codes')}
          {tab('arch', 'How it works')}
        </nav>
        {view === 'exp' && (
          <nav className="pills">
            {EXPERIMENTS.map((e, i) => (
              <button key={e.id} className={e.id === expId ? 'on' : ''} onClick={() => setExpId(e.id)}>
                <span className="n">{i + 1}</span>{e.title}
              </button>
            ))}
          </nav>
        )}
      </header>
      <main>
        {view === 'exp' && <ExperimentView key={exp.id} exp={exp} />}
        {view === 'opt' && <OptimizeView />}
        {view === 'play' && <Playground />}
        {view === 'ops' && <OpcodeExplorer />}
        {view === 'arch' && <Architecture />}
      </main>
    </div>
  );
}
