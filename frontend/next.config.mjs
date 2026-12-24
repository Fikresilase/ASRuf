export default {
  devIndicators: false,
  ...(process.env.NODE_ENV === "development"
    ? {
        experimental: { proxyClientMaxBodySize: "92mb" },
        async rewrites() {
          return [
            { source: "/t/:id", destination: "/" },
            { source: "/api/:path*", destination: "http://127.0.0.1:18108/api/:path*" },
          ];
        },
      }
    : { output: "export" }),
};
