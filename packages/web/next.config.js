const path = require('node:path')
const { withSentryConfig } = require('@sentry/nextjs/config')

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // next/jest uses this list to transform ESM-only dependencies.
  transpilePackages: ['uuid'],
  compiler: {
    relay: {
      src: './src',
      language: 'typescript',
    },
  },
  async rewrites() {
    return [
      // Proxy for Firebase auth redirects.
      {
        source: '/__/auth/:path*',
        destination: `https://${process.env.NEXT_PUBLIC_GOOGLE_FIREBASE_AUTH_DOMAIN_REDIRECT}/__/auth/:path*`,
      },
    ]
  },
  allowedDevOrigins: ['**.tpawplanner.com'],
}

module.exports = withSentryConfig(nextConfig, {
  sourcemaps: {
    delete: false,
  },
  widenClientFileUpload: true,
})
