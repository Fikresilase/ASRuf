// Public front for the asruf Worker, which holds the private connection.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.protocol === "http:") {
      // Refuse API calls rather than redirect, so clients stop sending secrets unencrypted.
      if (/^\/(api|v1)(\/|$)/.test(url.pathname))
        return new Response('{"detail":"Use https."}', {
          status: 403,
          headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
        });
      url.protocol = "https:";
      return Response.redirect(url.toString(), 308);
    }
    return env.ASRUF.fetch(request);
  },
};
