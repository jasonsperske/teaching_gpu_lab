/**
 * components.tsx — describe a GPU the way you'd describe a UI.
 *
 *   <GPU name="My GPU" sms={8}>
 *     <SM maxWarps={64} registers={65536}>
 *       <WarpSchedulers count={4} policy="gto" />
 *       <Divergence model="its" />
 *       <Coalescer sectorBytes={32} />
 *       <SharedMemory kb={100} banks={32} />
 *       <L1 kb={128} />
 *       <TensorCores mmaCycles={8} />
 *       <AsyncCopy tma />
 *     </SM>
 *     <L2 kb={4096} />
 *     <DRAM bytesPerCycle={64} />
 *   </GPU>
 *
 * Each component is a *declaration*. `describeGPU()` walks the element tree
 * and folds the props into a plain `GPUConfig` for the simulator. Leaving a
 * component out means the hardware doesn't have it (no <L1/> → no L1 cache,
 * no <TensorCores/> → no tensor cores). Rendering <GPU> on its own draws an
 * architecture card, so a config is also its own documentation.
 */
import { Children, Fragment, isValidElement, type ReactElement, type ReactNode } from 'react';
import { cloneConfig, DEFAULT_CONFIG, type CacheConfig, type DivergenceModelId, type GPUConfig, type SchedulerPolicyId } from '../core/config';
import { ArchitectureCard } from '../ui/ArchitectureCard';

type Kids = { children?: ReactNode };

export interface GPUProps extends Kids { name: string; sms?: number; clockGHz?: number; era?: string }
export interface SMProps extends Kids {
  warpSize?: 8 | 16 | 32 | 64; simdWidth?: number; maxWarps?: number; maxBlocks?: number; registers?: number;
  aluLatency?: number; sfuLatency?: number;
  /** integer / sfu passes per fma pass, and barrier cost; see config.ts */
  intPasses?: number; sfuPasses?: number; barrier?: { base: number; perWarp: number };
}
export interface WarpSchedulersProps { count?: number; policy?: SchedulerPolicyId }
export interface DivergenceProps { model: DivergenceModelId; compaction?: boolean }
export interface CoalescerProps { sectorBytes: number }
export interface SharedMemoryProps { kb: number; banks?: number; latency?: number }
export type L1Props = Partial<CacheConfig>;
export interface TensorCoresProps { mmaCycles: number }
export interface AsyncCopyProps { tma?: boolean }
export type L2Props = Partial<CacheConfig>;
export interface DRAMProps { bytesPerCycle?: number; latency?: number }

/* The components themselves render nothing except <GPU>; they exist to be read. */
export function GPU(props: GPUProps) { return <ArchitectureCard config={describeGPU(<GPU {...props} />)} era={props.era} />; }
export const SM = (_: SMProps) => null;
export const WarpSchedulers = (_: WarpSchedulersProps) => null;
export const Divergence = (_: DivergenceProps) => null;
export const Coalescer = (_: CoalescerProps) => null;
export const SharedMemory = (_: SharedMemoryProps) => null;
export const L1 = (_: L1Props) => null;
export const TensorCores = (_: TensorCoresProps) => null;
export const AsyncCopy = (_: AsyncCopyProps) => null;
export const L2 = (_: L2Props) => null;
export const DRAM = (_: DRAMProps) => null;

const defined = <T extends object>(o: T): Partial<T> =>
  Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== undefined && k !== 'children')) as Partial<T>;

function each(children: ReactNode, fn: (el: ReactElement<any>) => void) {
  Children.forEach(children, (c) => {
    if (!isValidElement(c)) return;
    const el = c as ReactElement<any>;
    // Fragments and plain wrapper components are transparent.
    if (el.type === Fragment) each(el.props.children, fn);
    else fn(el);
  });
}

/** Fold a <GPU> element tree into the simulator's config. */
export function describeGPU(el: ReactElement<GPUProps>): GPUConfig {
  if (el.type !== GPU) throw new Error('describeGPU expects a <GPU> element');
  const cfg = cloneConfig(DEFAULT_CONFIG);
  const p = el.props;
  cfg.name = p.name;
  if (p.sms) cfg.smCount = p.sms;
  if (p.clockGHz) cfg.clockGHz = p.clockGHz;
  // Hardware you don't declare, you don't get.
  cfg.sm.l1 = null; cfg.sm.tensor = null; cfg.sm.asyncCopy = false; cfg.sm.tma = false;

  each(p.children, (c) => {
    if (c.type === SM) {
      const p = defined(c.props as SMProps);
      Object.assign(cfg.sm, p);
      if (p.barrier) cfg.sm.barrier = { ...p.barrier };
      each(c.props.children, (s) => {
        const sp = s.props;
        if (s.type === WarpSchedulers) { if (sp.count) cfg.sm.schedulers = sp.count; if (sp.policy) cfg.sm.policy = sp.policy; }
        else if (s.type === Divergence) { cfg.sm.divergence = sp.model; cfg.sm.compaction = !!sp.compaction; }
        else if (s.type === Coalescer) cfg.sm.sectorBytes = sp.sectorBytes;
        else if (s.type === SharedMemory) { cfg.sm.sharedMemKB = sp.kb; if (sp.banks) cfg.sm.sharedBanks = sp.banks; if (sp.latency) cfg.sm.sharedLatency = sp.latency; }
        else if (s.type === L1) cfg.sm.l1 = { ...DEFAULT_CONFIG.sm.l1!, ...defined(sp) };
        else if (s.type === TensorCores) cfg.sm.tensor = { mmaCycles: sp.mmaCycles };
        else if (s.type === AsyncCopy) { cfg.sm.asyncCopy = true; cfg.sm.tma = !!sp.tma; }
      });
    } else if (c.type === L2) cfg.l2 = { ...cfg.l2, ...defined(c.props) };
    else if (c.type === DRAM) cfg.dram = { ...cfg.dram, ...defined(c.props) };
  });

  const lb = (cfg.sm.l1 as CacheConfig | null)?.lineBytes ?? cfg.l2.lineBytes;
  if (cfg.sm.sectorBytes > lb) cfg.sm.sectorBytes = lb;
  return cfg;
}
