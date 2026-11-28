import type { GPUConfig } from '../core/config';

/** A compact block diagram of a GPUConfig — what <GPU> renders on its own. */
export function ArchitectureCard({ config: c, era }: { config: GPUConfig; era?: string }) {
  const sm = c.sm;
  const chip = (label: string, on: boolean, title?: string) => (
    <span className={'chip' + (on ? ' on' : '')} title={title}>{label}</span>
  );
  return (
    <div className="arch">
      <div className="arch-head">
        <strong>{c.name}</strong>
        {era && <span className="muted"> · {era}</span>}
      </div>
      <div className="arch-sms">
        {Array.from({ length: c.smCount }, (_, i) => (
          <div className="arch-sm" key={i}>
            <div className="arch-sm-title">SM {i}</div>
            <div className="arch-scheds">
              {Array.from({ length: sm.schedulers }, (_, s) => <div className="arch-sched" key={s} title="warp scheduler" />)}
            </div>
            <div className="arch-mem">
              <span>SMEM {sm.sharedMemKB}K</span>
              <span>{sm.l1 ? `L1 ${sm.l1.kb}K` : 'no L1'}</span>
            </div>
          </div>
        ))}
      </div>
      <div className="arch-bar">L2 · {c.l2.kb >= 1024 ? `${c.l2.kb / 1024} MB` : `${c.l2.kb} KB`} · {c.l2.latency} cyc</div>
      <div className="arch-bar dram">DRAM · {c.dram.bytesPerCycle} B/cyc · {c.dram.latency} cyc</div>
      <div className="chips">
        {chip(`warp ${sm.warpSize}${sm.simdWidth < sm.warpSize ? ` / SIMD${sm.simdWidth}` : ''}`, true)}
        {chip(sm.policy.toUpperCase(), true, 'warp scheduling policy')}
        {chip(sm.divergence === 'its' ? 'ITS' : 'SIMT stack', true)}
        {sm.compaction && chip('Lane compaction', true, 'diverged paths only spend passes on active lanes')}
        {chip(`${sm.sectorBytes} B txns`, true)}
        {chip('Tensor cores', !!sm.tensor)}
        {chip('cp.async', sm.asyncCopy)}
        {chip('TMA', sm.tma)}
      </div>
    </div>
  );
}
