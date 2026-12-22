import type { NextConfig } from "next";

// The scoring API (showcase_api.py) runs on this PC. Proxying it through
// Next.js means one port is all a Cloudflare Tunnel needs to expose.
const API_URL = process.env.CLEARSCORE_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  allowedDevOrigins: ["*.trycloudflare.com"],
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/:path*` }];
  },
};

export default nextConfig;
