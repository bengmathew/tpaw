import type { init } from '@sentry/nextjs'

export const sentryTunnelPath = '/__ingress'

export const sentryOptions = {
  dsn: process.env.NEXT_PUBLIC_SENTRY_DSN,
  maxValueLength: 10000,
  tracesSampleRate: 1.0,
  dataCollection: {
    httpBodies: [],
    graphQL: { document: false, variables: false },
    databaseQueryData: false,
    stackFrameVariables: false,
    urlQueryParams: false,
  },
  beforeBreadcrumb: (breadcrumb) =>
    breadcrumb.category === 'console' ? null : breadcrumb,
  beforeSend(event) {
    if (event.request?.url) {
      const url = new URL(event.request.url)
      if (url.searchParams.has('params')) {
        url.searchParams.set('params', 'redacted')
        event.request.url = url.toString()
      }
    }

    if (event.request?.query_string) {
      const query = new URLSearchParams(event.request.query_string)
      if (query.has('params')) {
        query.set('params', 'redacted')
        event.request.query_string = query.toString()
      }
    }

    return event
  },
} satisfies Parameters<typeof init>[0]
