/**
 * source.ts — the simulator's own source, bundled as text, so the Op codes
 * tab shows exactly the code that runs.
 */
import ops from '../core/ops.ts?raw';
import sm from '../core/sm.ts?raw';
import memory from '../core/memory.ts?raw';
import divergence from '../core/divergence.ts?raw';
import isa from '../core/isa.ts?raw';
import type { SourceFile } from '../opcodeDocs';

const FILES: Record<SourceFile, string> = { ops, sm, memory, divergence, isa };

/** Pull out the code between `// #region name` and its `// #endregion`, dedented. */
export function region(file: SourceFile, name: string): string {
  const src = FILES[file];
  const start = src.indexOf(`// #region ${name}\n`);
  if (start < 0) return `// region "${name}" not found in ${file}.ts`;
  const from = start + `// #region ${name}\n`.length;
  const end = src.indexOf('// #endregion', from);
  const lines = src.slice(from, end).replace(/\s+$/, '').split('\n');
  const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
  return lines.map((l) => l.slice(indent)).join('\n');
}

const KEYWORDS = /\b(const|let|return|if|else|for|of|in|switch|case|break|continue|new|export|function|private|readonly|class|type|interface|while|true|false|null|undefined)\b/;
const TOKEN = /(\/\/.*$|\/\*[\s\S]*?\*\/)|('(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?\b)|([A-Za-z_$][\w$]*)/gm;

/** A tiny TypeScript highlighter: returns [text, className] tokens. */
export function highlight(code: string): [string, string][] {
  const out: [string, string][] = [];
  let last = 0;
  for (const m of code.matchAll(TOKEN)) {
    if (m.index! > last) out.push([code.slice(last, m.index), '']);
    const [t, comment, str, num, ident] = m;
    out.push([t, comment ? 'tk-c' : str ? 'tk-s' : num ? 'tk-n' : ident && KEYWORDS.test(ident) && ident.match(KEYWORDS)![0] === ident ? 'tk-k' : '']);
    last = m.index! + t.length;
  }
  if (last < code.length) out.push([code.slice(last), '']);
  return out;
}
