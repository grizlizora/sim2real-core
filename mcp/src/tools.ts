// SPDX-License-Identifier: MIT
// Thin MCP tool dispatch invoking the compiled Rust `sim2real` CLI (fail-closed).

import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export interface McpToolDef {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export interface McpToolResult {
  readonly content: ReadonlyArray<{ readonly type: 'text'; readonly text: string }>;
  readonly isError?: boolean;
}

export const MCP_TOOLS: readonly McpToolDef[] = [
  {
    name: 'sim2real_status',
    description: 'Return compiled sim2real-core binary status, ABI size, and architecture.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'sim2real_bench',
    description: 'Run the deterministic M4 benchmark & ablation suite (< 10 s); rejects unsupported suites.',
    inputSchema: {
      type: 'object',
      properties: { suite: { type: 'string' } },
      additionalProperties: false,
    },
  },
  {
    name: 'sim2real_step',
    description: 'Execute a single deterministic 1 kHz step on sim2real-core.',
    inputSchema: {
      type: 'object',
      properties: { tx: { type: 'number' }, fn: { type: 'number' } },
      additionalProperties: false,
    },
  },
  {
    name: 'sim2real_audit',
    description: 'Run live 3D Fisher audit (M5-F1), Simpson energy balance (M5-F2), and RG invariance.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
];

export function resolveSim2RealBinary(): string {
  const here = dirname(fileURLToPath(import.meta.url));
  const root = resolve(here, '..', '..');
  const targetDir = process.env.CARGO_TARGET_DIR ? resolve(process.env.CARGO_TARGET_DIR) : resolve(root, 'target');
  const ext = process.platform === 'win32' ? '.exe' : '';
  for (const profile of ['release', 'debug']) {
    const p = resolve(targetDir, profile, `sim2real${ext}`);
    if (existsSync(p)) return p;
  }
  throw new Error('sim2real binary not built; run `cargo build --release -p sim2real-cli`');
}

export function dispatchTool(name: string, args: Record<string, unknown> = {}): McpToolResult {
  try {
    const bin = resolveSim2RealBinary();
    if (name === 'sim2real_status') {
      const out = execFileSync(bin, ['audit', '--json'], { encoding: 'utf8', timeout: 15_000 });
      const parsed = JSON.parse(out.trim()) as Record<string, unknown>;
      return {
        content: [{ type: 'text', text: JSON.stringify({ binary: bin, platform: process.platform, arch: process.arch, ...parsed }) }],
      };
    }
    if (name === 'sim2real_audit') {
      const out = execFileSync(bin, ['audit', '--json'], { encoding: 'utf8', timeout: 15_000 });
      return { content: [{ type: 'text', text: out.trim() }] };
    }
    if (name === 'sim2real_bench') {
      const suite = typeof args.suite === 'string' && args.suite.length > 0 ? args.suite : 'm4';
      const out = execFileSync(bin, ['bench', '--suite', suite, '--json'], { encoding: 'utf8', timeout: 30_000 });
      return { content: [{ type: 'text', text: out.trim() }] };
    }
    if (name === 'sim2real_step') {
      const tx = typeof args.tx === 'number' && Number.isFinite(args.tx) ? String(args.tx) : '0.003';
      const fn = typeof args.fn === 'number' && Number.isFinite(args.fn) ? String(args.fn) : '0.75';
      const out = execFileSync(bin, ['step', '--tx', tx, '--fn', fn], { encoding: 'utf8', timeout: 10_000 });
      return { content: [{ type: 'text', text: out.trim() }] };
    }
    return { content: [{ type: 'text', text: `Unknown tool: ${name}` }], isError: true };
  } catch (err) {
    return {
      content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
      isError: true,
    };
  }
}
