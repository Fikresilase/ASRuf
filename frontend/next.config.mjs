export default {
  devIndicators: false,
  ...(process.env.NODE_ENV === "development"
    ? {
        async rewrites() {
          return [{ source: "/t/:id", destination: "/" }];
        },
      }
    : { output: "export" }),
};
