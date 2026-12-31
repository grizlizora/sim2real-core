// SPDX-License-Identifier: MIT
// Thin headless Node 22+ TypeScript MCP server supporting BOTH stdio & Streamable HTTP.

import { createServer, type Server } from 'node:http';
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dispatchTool, MCP_TOOLS } from './tools.ts';

export interface JsonRpcReq {
  readonly jsonrpc?: string;
  readonly id?: string | number | null;
  readonly method?: string;
  readonly params?: Record<string, unknown>;
}

const MAX_HTTP_BODY_BYTES = 1_048_576;

export function handleJsonRpcMessage(req: unknown): Record<string, unknown> | null {
  if (req === null || typeof req !== 'object' || Array.isArray(req)) {
    return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
  }
  const msg = req as JsonRpcReq;
  // Per JSON-RPC 2.0: any notification without an `id` field MUST receive NO response!
  if (!Object.prototype.hasOwnProperty.call(msg, 'id')) {
    return null;
  }
  const id = msg.id ?? null;
  switch (msg.method) {
    case 'initialize':
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          serverInfo: { name: 'sim2real-core-mcp', version: '0.1.0' },
          capabilities: { tools: {} },
        },
      };
    case 'tools/list':
      return { jsonrpc: '2.0', id, result: { tools: MCP_TOOLS } };
    case 'tools/call': {
      const name = typeof msg.params?.name === 'string' ? msg.params.name : '';
      const args = (msg.params?.arguments ?? {}) as Record<string, unknown>;
      return { jsonrpc: '2.0', id, result: dispatchTool(name, args) };
    }
    default:
      return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${String(msg.method)}` } };
  }
}

export function startStdioServer(): void {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const resp = handleJsonRpcMessage(JSON.parse(trimmed) as JsonRpcReq);
      if (resp) process.stdout.write(`${JSON.stringify(resp)}\n`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: msg } })}\n`);
    }
  });
}

export function startHttpServer(port: number, host = '127.0.0.1'): Server {
  const server = createServer((req, res) => {
    if (req.method !== 'POST' || req.url !== '/mcp') {
      res.writeHead(404, { 'Content-Type': 'application/json' }).end('{"error":"use POST /mcp"}');
      return;
    }
    const chunks: Buffer[] = [];
    let bytes = 0;
    let aborted = false;
    req.on('data', (chunk: Buffer) => {
      bytes += chunk.length;
      if (bytes > MAX_HTTP_BODY_BYTES) {
        aborted = true;
        res.writeHead(413, { 'Content-Type': 'application/json' })
          .end('{"error":"payload_too_large"}');
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (aborted) return;
      try {
        const body = Buffer.concat(chunks).toString('utf8');
        const resp = handleJsonRpcMessage(JSON.parse(body));
        if (!resp) { res.writeHead(202).end(); return; }
        res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(resp));
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        res.writeHead(400, { 'Content-Type': 'application/json' })
          .end(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: msg } }));
      }
    });
  });
  server.listen(port, host);
  return server;
}

if (fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '')) {
  const httpIdx = process.argv.indexOf('--http');
  if (httpIdx !== -1) {
    const port = Number(process.argv[httpIdx + 1] ?? '9200');
    startHttpServer(Number.isFinite(port) ? port : 9200);
  } else {
    startStdioServer();
  }
}
