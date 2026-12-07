import * as Sentry from '@sentry/nextjs'
import { sentryOptions, sentryTunnelPath } from './src/Utils/SentryOptions'

declare global {
  interface Window {
    __sentryLastErrorId?: string
  }
}

Sentry.init({
  ...sentryOptions,
  tunnel: { path: sentryTunnelPath },
})

Sentry.addEventProcessor((event) => {
  if ((event.exception?.values?.length ?? 0) > 0) {
    window.__sentryLastErrorId = event.event_id
  }
  return event
})

export const onRouterTransitionStart = Sentry.captureRouterTransitionStart
