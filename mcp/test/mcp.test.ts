// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import test from 'node:test';
import { handleJsonRpcMessage, startHttpServer } from '../src/server.ts';

test('MCP initialize, tools/list, and silent notification handling', () => {
  assert.equal(handleJsonRpcMessage({ jsonrpc: '2.0', method: 'notifications/initialized' }), null);
  assert.equal(handleJsonRpcMessage({ jsonrpc: '2.0', method: 'notifications/cancelled' }), null);
  const init = handleJsonRpcMessage({ jsonrpc: '2.0', id: 1, method: 'initialize' });
  assert.ok(init && 'result' in init);
  const list = handleJsonRpcMessage({ jsonrpc: '2.0', id: 2, method: 'tools/list' }) as {
    result: { tools: Array<{ name: string }> };
  };
  assert.deepEqual(list.result.tools.map((t) => t.name), ['sim2real_status', 'sim2real_bench', 'sim2real_step', 'sim2real_audit']);
});

test('MCP fail-closed unknown suite and real audit/step over Streamable HTTP', async () => {
  const bad = handleJsonRpcMessage({
    jsonrpc: '2.0', id: 3, method: 'tools/call',
    params: { name: 'sim2real_bench', arguments: { suite: 'nonexistent' } },
  }) as { result: { isError?: boolean } };
  assert.equal(bad.result.isError, true);

  const srv = startHttpServer(0, '127.0.0.1');
  await new Promise<void>((r) => srv.once('listening', r));
  const addr = srv.address();
  assert.ok(addr && typeof addr === 'object');
  try {
    const resp = await fetch(`http://127.0.0.1:${addr.port}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'sim2real_audit', arguments: {} } }),
    });
    assert.equal(resp.status, 200);
    const json = (await resp.json()) as { result: { content: Array<{ text: string }>; isError?: boolean } };
    assert.ok(!json.result.isError);
    const parsed = JSON.parse(json.result.content[0].text) as { status: string; contact_state_bytes: number; fisher_rho_leak: number };
    assert.equal(parsed.status, 'PASS');
    assert.equal(parsed.contact_state_bytes, 248);
    assert.ok(parsed.fisher_rho_leak < 1e-6);
  } finally {
    await new Promise<void>((r) => srv.close(() => r()));
  }
});
