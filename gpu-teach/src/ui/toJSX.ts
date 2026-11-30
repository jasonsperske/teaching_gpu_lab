import type { GPUConfig } from '../core/config';

/** Print a GPUConfig back out as the JSX that would produce it. */
export function toJSX(c: GPUConfig): string {
  const sm = c.sm;
  const timing = [
    sm.aluLatency !== 4 ? ` aluLatency={${sm.aluLatency}}` : '',
    sm.sfuLatency !== 20 ? ` sfuLatency={${sm.sfuLatency}}` : '',
    sm.intPasses !== 1 ? ` intPasses={${sm.intPasses}}` : '',
    sm.sfuPasses !== 4 ? ` sfuPasses={${sm.sfuPasses}}` : '',
    sm.barrier.base || sm.barrier.perWarp ? ` barrier={{ base: ${sm.barrier.base}, perWarp: ${sm.barrier.perWarp} }}` : '',
  ].join('');
  const lines = [
    `<GPU name="${c.name}" sms={${c.smCount}} clockGHz={${c.clockGHz}}>`,
    `  <SM warpSize={${sm.warpSize}} simdWidth={${sm.simdWidth}} maxWarps={${sm.maxWarps}} maxBlocks={${sm.maxBlocks}} registers={${sm.registers}}${timing}>`,
    `    <WarpSchedulers count={${sm.schedulers}} policy="${sm.policy}" />`,
    `    <Divergence model="${sm.divergence}"${sm.compaction ? ' compaction' : ''} />`,
    `    <Coalescer sectorBytes={${sm.sectorBytes}} />`,
    `    <SharedMemory kb={${sm.sharedMemKB}} banks={${sm.sharedBanks}}${sm.sharedLatency !== 24 ? ` latency={${sm.sharedLatency}}` : ''} />`,
  ];
  if (sm.l1) lines.push(`    <L1 kb={${sm.l1.kb}} ways={${sm.l1.ways}} latency={${sm.l1.latency}} />`);
  if (sm.tensor) lines.push(`    <TensorCores mmaCycles={${sm.tensor.mmaCycles}} />`);
  if (sm.asyncCopy) lines.push(sm.tma ? '    <AsyncCopy tma />' : '    <AsyncCopy />');
  lines.push(
    '  </SM>',
    `  <L2 kb={${c.l2.kb}} latency={${c.l2.latency}} bytesPerCycle={${c.l2.bytesPerCycle ?? 128}} />`,
    `  <DRAM bytesPerCycle={${c.dram.bytesPerCycle}} latency={${c.dram.latency}} />`,
    '</GPU>',
  );
  return lines.join('\n');
}
