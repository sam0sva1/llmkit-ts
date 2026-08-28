/** Shared test doubles for the adapter tests. Not part of the public API. */

export interface CapturedRequest {
  url: string;
  headers: Headers;
  body: Record<string, unknown>;
}

export interface CaptureFetch {
  requests: CapturedRequest[];
  fetch: typeof globalThis.fetch;
}

/** okCompletion is a minimal successful chat.completion body. */
export function okCompletion(over: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: 'gen-1',
    object: 'chat.completion',
    created: 1,
    model: 'vendor/model-2026-01-01',
    choices: [
      {
        index: 0,
        finish_reason: 'stop',
        message: { role: 'assistant', content: '{"ok":true}' },
      },
    ],
    usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
    ...over,
  };
}

/**
 * captureFetch records every outgoing request and answers from a script of
 * responses (the last entry repeats). Unit tests never reach the network —
 * this is the network.
 */
export function captureFetch(
  script: Array<{ status: number; body: Record<string, unknown> }> = [
    { status: 200, body: okCompletion() },
  ],
): CaptureFetch {
  const requests: CapturedRequest[] = [];
  let call = 0;

  const fetchImpl = (async (
    input: Parameters<typeof globalThis.fetch>[0],
    init?: RequestInit,
  ): Promise<Response> => {
    let url: string;
    let headers: Headers;
    let rawBody: string;
    if (input instanceof Request) {
      url = input.url;
      headers = new Headers(input.headers);
      rawBody = await input.clone().text();
    } else {
      url = String(input);
      headers = new Headers(init?.headers);
      rawBody = typeof init?.body === 'string' ? init.body : '';
    }
    requests.push({ url, headers, body: JSON.parse(rawBody) as Record<string, unknown> });

    const step = script[Math.min(call, script.length - 1)]!;
    call++;
    return new Response(JSON.stringify(step.body), {
      status: step.status,
      headers: { 'content-type': 'application/json' },
    });
  }) as typeof globalThis.fetch;

  return { requests, fetch: fetchImpl };
}
