// Forward the original path, method, headers and body to the private gateway.
// The gateway applies authentication, upload limits and security headers.
export default {
  async fetch(request, env) {
    try {
      const upstream = new URL(request.url);
      upstream.hostname = "gateway";
      upstream.protocol = "http:";
      upstream.port = "8080";
      return await env.ASRUF_GATEWAY.fetch(new Request(upstream, request));
    } catch {
      return new Response('{"detail":"Temporarily unavailable."}', {
        status: 503,
        headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
      });
    }
  },
};
