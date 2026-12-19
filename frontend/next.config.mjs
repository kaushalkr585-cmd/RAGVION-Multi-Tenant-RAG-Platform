import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";

/** @type {import('next').NextConfig} */
const nextConfig = (phase) => {
  const isDev = phase === PHASE_DEVELOPMENT_SERVER;
  const scriptSrc = isDev
    ? "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://apis.google.com https://accounts.google.com"
    : "script-src 'self' 'unsafe-inline' https://apis.google.com https://accounts.google.com";
  const connectSrc = isDev
    ? "connect-src 'self' https: http: ws: wss:"
    : "connect-src 'self' https:";
  const imgSrc = isDev
    ? "img-src 'self' data: blob: https: http:"
    : "img-src 'self' data: blob: https:";
  const cspValue = [
    "default-src 'self'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    "frame-src 'self' https://docs.google.com https://accounts.google.com https://content.googleapis.com",
    "object-src 'none'",
    scriptSrc,
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com data:",
    imgSrc,
    "worker-src 'self' blob:",
    connectSrc,
  ].join("; ");

  const headersList = [
    { key: "X-Content-Type-Options", value: "nosniff" },
    { key: "X-Frame-Options", value: "DENY" },
    { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
    { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
    { key: "Content-Security-Policy", value: cspValue },
  ];
  if (!isDev) {
    headersList.push({
      key: "Strict-Transport-Security",
      value: "max-age=31536000; includeSubDomains",
    });
  }

  return {
    distDir: process.env.NEXT_DIST_DIR || (isDev ? ".next-dev" : ".next"),
    output: "standalone",
    images: {
      unoptimized: true,
    },
    async headers() {
      return [
        {
          source: "/(.*)",
          headers: headersList,
        },
      ];
    },
    webpack: (config) => {
      config.resolve.alias.canvas = false;
      return config;
    },
  };
};

export default nextConfig;
